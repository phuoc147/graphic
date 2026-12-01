import { Camera, GraphicEngine, engine_factory } from "../engine";
import type { GlobalContext, GraphicProgram } from "../engine";
import { BaseMemory } from "../memory";
import type { Allocator, NumberArray, NumberArrayType } from "../memory";
import { BiMapStore } from "../helper";

const DEPTH_FORMAT: GPUTextureFormat = "depth24plus";

// Float32 and Uint32 elements are both 4 bytes
const NUMBER_BYTES = 4;

// data is a GPUBuffer, used directly: writes go straight to VRAM, reads are async
class WebGPUMemory extends BaseMemory {
    data: GPUBuffer;
    private engine: WebGPUEngine;
    private label: string;
    private usage: GPUBufferUsageFlags;
    private array_type: NumberArrayType;

    constructor(
        engine: WebGPUEngine,
        label: string,
        usage: GPUBufferUsageFlags,
        allocator: Allocator,
        unit_size = 1,
        stride = 1,
        array_type: NumberArrayType = Float32Array,
    ) {
        super(allocator, unit_size, stride);
        this.engine = engine;
        this.label = label;
        this.usage = usage;
        this.array_type = array_type;
        this.data = this.create_buffer(allocator.capacity);
    }

    private get device(): GPUDevice {
        return this.engine.device!;
    }

    private get element_bytes(): number {
        return this.stride * NUMBER_BYTES;
    }

    // The CPU cannot read VRAM directly: copy into a MAP_READ buffer, then wait for the map
    async read(offset: number, count: number): Promise<NumberArray> {
        const size = count * this.element_bytes;
        const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.data, offset * this.element_bytes, staging, 0, size);
        this.device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        // Byte copy, so it works for any element type
        const result = new this.array_type(count * this.stride);
        new Uint8Array(result.buffer).set(new Uint8Array(staging.getMappedRange()));
        staging.destroy();
        return result;
    }

    write(offset: number, values: ArrayLike<number>) {
        // writeBuffer takes a typed array of the buffer's own element type
        const array = values instanceof (this.array_type as unknown as Function)
            ? (values as NumberArray)
            : this.to_array(values);
        this.device.queue.writeBuffer(this.data, offset * this.element_bytes, array);
    }

    destroy() {
        const data = this.data;
        this.engine.after_submit(() => data.destroy());
    }

    // Submitted right away, so writeBuffer calls made after this land after the copy.
    // Commands recorded earlier this frame keep using the old buffer, destroyed after the frame's submit
    protected grow_data(units: number) {
        const size = units * this.unit_size * this.element_bytes;
        if (size <= this.data.size) return;
        const old = this.data;
        this.data = this.create_buffer(units);
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(old, 0, this.data, 0, old.size);
        this.device.queue.submit([encoder.finish()]);
        this.engine.after_submit(() => old.destroy());
    }

    // copyBufferToBuffer refuses the same buffer as source and destination, so go through a temporary one
    protected move_data(from: number, to: number, count: number) {
        const size = count * this.element_bytes;
        const temp = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.data, from * this.element_bytes, temp, 0, size);
        encoder.copyBufferToBuffer(temp, 0, this.data, to * this.element_bytes, size);
        this.device.queue.submit([encoder.finish()]);
        this.engine.after_submit(() => temp.destroy());
    }

    private to_array(values: ArrayLike<number>): NumberArray {
        const array = new this.array_type(values.length);
        array.set(values);
        return array;
    }

    private create_buffer(units: number): GPUBuffer {
        return this.device.createBuffer({
            label: this.label,
            size: Math.max(NUMBER_BYTES, units * this.unit_size * this.element_bytes),
            usage: this.usage | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
    }
}

// Shared by every program; encoder / canvas_texture / pass are set only during a frame
interface WebGPUGlobalContext extends GlobalContext {
    device: GPUDevice | null;
    encoder: GPUCommandEncoder | null;
    canvas_texture: GPUTexture | null;
    depth: GPUTexture | null;
    pass: GPURenderPassEncoder | null;
}

type AnyPipeline = GPURenderPipeline | GPUComputePipeline;

// Only general tools; anything specific to one way of drawing lives in that program's ctx
class WebGPUEngine extends GraphicEngine<WebGPUGlobalContext> {
    global_ctx: WebGPUGlobalContext = {
        screen: { width: 0, height: 0 },
        camera: new Camera(),
        time: 0,
        delta: 0,
        memories: new BiMapStore<string, BaseMemory>(),
        device: null,
        encoder: null,
        canvas_texture: null,
        depth: null,
        pass: null,
    };

    context: GPUCanvasContext | null = null;
    format: GPUTextureFormat = "bgra8unorm";

    private depth_texture: GPUTexture | null = null;
    private buffers: Map<object, Map<string, GPUBuffer>> = new Map();
    private modules: Map<GraphicProgram<any, any>, GPUShaderModule> = new Map();
    private pipelines: Map<GraphicProgram<any, any>, Map<string, AnyPipeline>> = new Map();
    private submitted_callbacks: (() => void)[] = [];

    get device(): GPUDevice | null {
        return this.global_ctx.device;
    }

    async load() {
        if (!navigator.gpu) {
            throw new Error("WebGPU is not supported in this browser");
        }
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
            throw new Error("Failed to request GPU adapter");
        }
        const device = await adapter.requestDevice();
        const context = this.canvas.getContext("webgpu");
        if (!context) {
            throw new Error("Failed to get WebGPU canvas context");
        }
        this.sync_canvas_size();
        this.format = navigator.gpu.getPreferredCanvasFormat();
        context.configure({ device, format: this.format, alphaMode: "opaque" });

        this.global_ctx.device = device;
        this.context = context;
        this.resize(this.canvas.width, this.canvas.height);
        this.is_loaded = true;
    }

    resize(width: number, height: number) {
        const device = this.device;
        if (!device) return;
        this.depth_texture?.destroy();
        this.depth_texture = device.createTexture({
            label: "depth",
            size: [width, height],
            format: DEPTH_FORMAT,
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.global_ctx.screen.width = width;
        this.global_ctx.screen.height = height;
    }

    protected begin_frame() {
        const frame = this.global_ctx;
        frame.encoder = this.device!.createCommandEncoder();
        frame.canvas_texture = this.context!.getCurrentTexture();
        frame.depth = this.depth_texture;
    }

    protected end_frame() {
        const frame = this.global_ctx;
        // The encoder cannot finish with a pass still open
        if (frame.pass) {
            console.error("A pass was left open at the end of the frame; closing it");
            this.close_pass();
        }
        this.device!.queue.submit([frame.encoder!.finish()]);
        frame.encoder = null;
        frame.canvas_texture = null;
        const callbacks = this.submitted_callbacks;
        this.submitted_callbacks = [];
        for (const callback of callbacks) callback();
    }

    // ---- Tools for programs ----

    // Render pass on the canvas with the shared depth buffer. clear: clears color and depth; null keeps what earlier programs drew
    open_pass(clear: GPUColor | null = null): GPURenderPassEncoder {
        const frame = this.global_ctx;
        if (!frame.encoder || !frame.canvas_texture || !frame.depth) {
            throw new Error("open_pass can only run inside a frame");
        }
        if (frame.pass) {
            throw new Error("A pass is already open; close it before opening another");
        }
        frame.pass = frame.encoder.beginRenderPass({
            colorAttachments: [{
                view: frame.canvas_texture.createView(),
                clearValue: clear ?? undefined,
                loadOp: clear ? "clear" : "load",
                storeOp: "store",
            }],
            depthStencilAttachment: {
                view: frame.depth.createView(),
                depthClearValue: 1,
                depthLoadOp: clear ? "clear" : "load",
                depthStoreOp: "store",
            },
        });
        return frame.pass;
    }

    close_pass() {
        this.global_ctx.pass?.end();
        this.global_ctx.pass = null;
    }

    // Runs after this frame's submit, or right away outside a frame; e.g. destroying a buffer the frame may still use
    after_submit(callback: () => void) {
        if (this.global_ctx.encoder) {
            this.submitted_callbacks.push(callback);
        } else {
            callback();
        }
    }

    // Cached per (owner, name); recreated if the size changes. Freed by release_buffers(owner),
    // which also runs when the owner program is removed
    request_buffer(owner: object, name: string, descriptor: GPUBufferDescriptor): GPUBuffer {
        let owned = this.buffers.get(owner);
        if (!owned) {
            owned = new Map();
            this.buffers.set(owner, owned);
        }
        const cached = owned.get(name);
        if (cached && cached.size === descriptor.size) return cached;
        if (cached) this.after_submit(() => cached.destroy());
        const buffer = this.device!.createBuffer(descriptor);
        owned.set(name, buffer);
        return buffer;
    }

    release_buffers(owner: object) {
        const owned = this.buffers.get(owner);
        if (!owned) return;
        for (const buffer of owned.values()) this.after_submit(() => buffer.destroy());
        this.buffers.delete(owner);
    }

    // Compiled once per program from program.source
    get_module(program: GraphicProgram<any, any>): GPUShaderModule {
        const cached = this.modules.get(program);
        if (cached) return cached;
        const module = this.device!.createShaderModule({ label: program.name, code: program.source });
        // WGSL errors do not throw; they are reported asynchronously
        module.getCompilationInfo().then((info) => {
            for (const message of info.messages) {
                console.error(`[${program.name}] ${message.lineNum}:${message.linePos} ${message.message}`);
            }
        });
        this.modules.set(program, module);
        return module;
    }

    // key tells apart several pipelines of one program; describe runs only on the first call
    get_render_pipeline(
        program: GraphicProgram<any, any>,
        key: string,
        describe: (module: GPUShaderModule) => GPURenderPipelineDescriptor,
    ): GPURenderPipeline {
        return this.cache_pipeline(program, key, () => this.device!.createRenderPipeline(describe(this.get_module(program)))) as GPURenderPipeline;
    }

    get_compute_pipeline(
        program: GraphicProgram<any, any>,
        key: string,
        describe: (module: GPUShaderModule) => GPUComputePipelineDescriptor,
    ): GPUComputePipeline {
        return this.cache_pipeline(program, key, () => this.device!.createComputePipeline(describe(this.get_module(program)))) as GPUComputePipeline;
    }

    // Pipelines and modules have no destroy(); dropping the references lets them be garbage collected
    protected override on_program_removed(program: GraphicProgram<any, any>) {
        this.pipelines.delete(program);
        this.modules.delete(program);
        this.release_buffers(program);
    }

    private cache_pipeline(program: GraphicProgram<any, any>, key: string, create: () => AnyPipeline): AnyPipeline {
        let owned = this.pipelines.get(program);
        if (!owned) {
            owned = new Map();
            this.pipelines.set(program, owned);
        }
        let pipeline = owned.get(key);
        if (!pipeline) {
            pipeline = create();
            owned.set(key, pipeline);
        }
        return pipeline;
    }
}

engine_factory.register("webgpu", (canvas) => new WebGPUEngine(canvas));

export { WebGPUEngine, WebGPUMemory, DEPTH_FORMAT };
export type { WebGPUGlobalContext };
