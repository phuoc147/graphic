import { GraphicProgram, MeshObject } from "../engine";
import type { GraphicObject } from "../engine";
import { RangeAllocator, SegmentAllocator, units_of } from "../memory";
import type { MemoryPointer } from "../memory";
import { MeshletBuilder, VERTEX_STRIDE } from "../meshlet";
import { DEPTH_FORMAT, WebGPUMemory } from "./engine";
import type { WebGPUEngine } from "./engine";

// ================= Clear =================

interface ClearContext {
    color: GPUColor;
}

class ClearProgram extends GraphicProgram<ClearContext, WebGPUEngine> {
    constructor(ctx: ClearContext = { color: { r: 0.22, g: 0.22, b: 0.22, a: 1 } }) {
        super("clear", "", ctx);
    }

    run(engine: WebGPUEngine) {
        engine.open_pass(this.ctx.color);
        engine.close_pass();
    }
}

// ================= Meshlet (method B) =================

const SEGMENT_VERTICES = 64;
const SEGMENT_TRIANGLES = 124;
const SEGMENT_INDICES = SEGMENT_TRIANGLES * 3;
const MODEL_STRIDE = 16; // mat4x4f
const DRAW_STRIDE = 4;   // SegmentDraw: 4 x u32
const INITIAL_SEGMENTS = 256;
const INITIAL_MODELS = 64;

/*
One instance per segment, one draw per frame. The shader pulls its vertices itself:
  draws[instance] tells which segment and model; index_data holds indices local to the segment.
*/
const MESHLET_SOURCE = /* wgsl */ `
const SEG_V: u32 = ${SEGMENT_VERTICES}u;
const SEG_I: u32 = ${SEGMENT_INDICES}u;
const STRIDE: u32 = ${VERTEX_STRIDE}u;

struct Frame {
    view_proj: mat4x4f,
}

struct SegmentDraw {
    segment: u32,
    triangle_count: u32,
    model: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> vertex_data: array<f32>;
@group(0) @binding(2) var<storage, read> index_data: array<u32>;
@group(0) @binding(3) var<storage, read> draws: array<SegmentDraw>;
@group(0) @binding(4) var<storage, read> models: array<mat4x4f>;

struct VertexOut {
    @builtin(position) clip_position: vec4f,
    @location(0) normal: vec3f,
    @location(1) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32, @builtin(instance_index) d: u32) -> VertexOut {
    // Every vertex of this instance reads the same draws[d], so it comes from cache
    let draw = draws[d];
    var out: VertexOut;

    // Past the segment's last triangle: all three corners on one point, zero area, nothing drawn
    if (i >= draw.triangle_count * 3u) {
        out.clip_position = vec4f(0.0, 0.0, 0.0, 1.0);
        return out;
    }

    let local = index_data[draw.segment * SEG_I + i];
    let base = (draw.segment * SEG_V + local) * STRIDE;
    let position = vec3f(vertex_data[base], vertex_data[base + 1u], vertex_data[base + 2u]);
    let normal = vec3f(vertex_data[base + 3u], vertex_data[base + 4u], vertex_data[base + 5u]);
    let model = models[draw.model];

    out.clip_position = frame.view_proj * model * vec4f(position, 1.0);
    // Correct only for uniform scale; non-uniform scale needs the inverse-transpose matrix
    out.normal = (model * vec4f(normal, 0.0)).xyz;
    out.uv = vec2f(vertex_data[base + 6u], vertex_data[base + 7u]);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
    let n = normalize(in.normal);
    let key_light = normalize(vec3f(0.4, -0.5, 0.8));   // world space, Z up
    let fill_light = normalize(vec3f(-0.6, 0.4, 0.2));
    let diffuse = max(dot(n, key_light), 0.0) * 0.7 + max(dot(n, fill_light), 0.0) * 0.2;
    let base_color = vec3f(0.8, 0.8, 0.8);
    return vec4f(base_color * (0.2 + diffuse), 1.0);
}
`;

// One segment of the program's GPU form of a mesh
interface Meshlet {
    segment: number;
    vertex_count: number;
    triangle_count: number;
}

// The program's GPU form of one MeshObject; versions = the mesh pointers' versions at upload
interface MeshletResource {
    meshlets: Meshlet[];
    vertices: MemoryPointer;
    indices: MemoryPointer;
    model: MemoryPointer;
    versions: number[];
}

// vertex_memory (unit = 64 vertices) and index_memory (unit = 372 indices) share segment_allocator,
// so segment k of both belong together
interface MeshletContext {
    segment_allocator: SegmentAllocator;
    vertex_memory: WebGPUMemory;
    index_memory: WebGPUMemory;
    model_memory: WebGPUMemory;
    builder: MeshletBuilder;
    resources: Map<MeshObject, MeshletResource>;
    draw_capacity: number;
    bound: GPUBuffer[];
    bind_group: GPUBindGroup | null;
}

class MeshletProgram extends GraphicProgram<MeshletContext | null, WebGPUEngine> {
    constructor() {
        super("meshlet", MESHLET_SOURCE, null);
    }

    setup(engine: WebGPUEngine) {
        const segment_allocator = new SegmentAllocator(INITIAL_SEGMENTS);
        const storage = GPUBufferUsage.STORAGE;
        this.ctx = {
            segment_allocator,
            vertex_memory: new WebGPUMemory(engine, "meshlet vertices", storage, segment_allocator, SEGMENT_VERTICES, VERTEX_STRIDE),
            index_memory: new WebGPUMemory(engine, "meshlet indices", storage, segment_allocator, SEGMENT_INDICES, 1, Uint32Array),
            model_memory: new WebGPUMemory(engine, "meshlet models", storage, new RangeAllocator(INITIAL_MODELS), 1, MODEL_STRIDE),
            builder: new MeshletBuilder(SEGMENT_VERTICES, SEGMENT_TRIANGLES),
            resources: new Map(),
            draw_capacity: 0,
            bound: [],
            bind_group: null,
        };
    }

    release(_engine: WebGPUEngine) {
        const ctx = this.ctx;
        if (!ctx) return;
        ctx.vertex_memory.destroy();
        ctx.index_memory.destroy();
        ctx.model_memory.destroy();
        this.ctx = null;
    }

    attach_object(_engine: WebGPUEngine, object: GraphicObject) {
        if (object instanceof MeshObject) this.upload(object);
    }

    detach_object(_engine: WebGPUEngine, object: GraphicObject) {
        if (!(object instanceof MeshObject)) return;
        const resource = this.ctx?.resources.get(object);
        if (!resource) return;
        this.free(resource);
        this.ctx!.resources.delete(object);
    }

    run(engine: WebGPUEngine) {
        const ctx = this.ctx!;
        const device = engine.device!;

        // Re-upload meshes whose attributes changed, collect one draw per segment, write model matrices
        const draws: number[] = [];
        for (const object of this.objects.values()) {
            if (!(object instanceof MeshObject)) continue;
            const resource = this.upload(object);
            resource.model.set(0, object.transform.toMatrix().data);
            const model = resource.model.offset_of(0);
            for (const meshlet of resource.meshlets) {
                draws.push(meshlet.segment, meshlet.triangle_count, model, 0);
            }
        }
        const count = draws.length / DRAW_STRIDE;
        if (count === 0) return;

        const frame_uniform = engine.request_buffer(this, "frame", {
            label: "meshlet frame",
            size: 64,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const { width, height } = engine.global_ctx.screen;
        const view_projection = engine.global_ctx.camera.view_projection(width / Math.max(height, 1));
        device.queue.writeBuffer(frame_uniform, 0, view_projection.data as Float32Array<ArrayBuffer>);

        // Grows by doubling so the buffer is not recreated every frame
        while (ctx.draw_capacity < count) ctx.draw_capacity = Math.max(64, ctx.draw_capacity * 2);
        const draw_buffer = engine.request_buffer(this, "draws", {
            label: "meshlet draws",
            size: ctx.draw_capacity * DRAW_STRIDE * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(draw_buffer, 0, new Uint32Array(draws));

        const pipeline = engine.get_render_pipeline(this, "meshlet", (module) => ({
            label: "meshlet",
            layout: "auto",
            vertex: { module, entryPoint: "vs_main" },
            fragment: { module, entryPoint: "fs_main", targets: [{ format: engine.format }] },
            primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
            depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less" },
        }));

        // A grow or a bigger draw buffer swaps a GPUBuffer, so the bind group is rebuilt only then
        const buffers = [frame_uniform, ctx.vertex_memory.data, ctx.index_memory.data, draw_buffer, ctx.model_memory.data];
        if (!ctx.bind_group || buffers.some((buffer, i) => buffer !== ctx.bound[i])) {
            ctx.bind_group = device.createBindGroup({
                label: "meshlet",
                layout: pipeline.getBindGroupLayout(0),
                entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
            });
            ctx.bound = buffers;
        }

        const pass = engine.open_pass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, ctx.bind_group);
        pass.draw(SEGMENT_INDICES, count);
        engine.close_pass();
    }

    // Builds the GPU form once, and again when any attribute pointer was written since
    private upload(mesh: MeshObject): MeshletResource {
        const ctx = this.ctx!;
        const versions = [mesh.positions.version, mesh.normals.version, mesh.uvs.version, mesh.indices.version];
        const existing = ctx.resources.get(mesh);
        if (existing && existing.versions.every((version, i) => version === versions[i])) return existing;

        const model = existing?.model ?? ctx.model_memory.alloc(1);
        if (existing) this.free_segments(existing);

        const built = ctx.builder.build_mesh(mesh);
        const slots = this.alloc_segments(built.length);
        const vertices = ctx.vertex_memory.attach(slots.map((slot) => ({ ...slot })), built.length * SEGMENT_VERTICES);
        const indices = ctx.index_memory.attach(slots.map((slot) => ({ ...slot })), built.length * SEGMENT_INDICES);

        const segments = slots.flatMap((slot) => Array.from({ length: slot.length }, (_, i) => slot.offset + i));
        const meshlets = built.map((data, k) => {
            vertices.set_batch(k * SEGMENT_VERTICES, data.vertices);
            indices.set_batch(k * SEGMENT_INDICES, data.indices);
            return { segment: segments[k], vertex_count: data.vertex_count, triangle_count: data.triangle_count };
        });

        const resource = { meshlets, vertices, indices, model, versions };
        ctx.resources.set(mesh, resource);
        return resource;
    }

    // Shared allocator: take the segments once, then grow both memories to match
    private alloc_segments(count: number) {
        const ctx = this.ctx!;
        const allocator = ctx.segment_allocator;
        let slots = allocator.alloc(count);
        if (!slots) {
            const capacity = Math.max(allocator.capacity * 2, allocator.capacity + count);
            ctx.vertex_memory.grow(capacity);
            ctx.index_memory.grow(capacity);
            slots = allocator.alloc(count)!;
        }
        return slots;
    }

    private free_segments(resource: MeshletResource) {
        const ctx = this.ctx!;
        if (units_of(resource.vertices.slots) > 0) ctx.segment_allocator.free(resource.vertices.slots);
        ctx.vertex_memory.detach(resource.vertices);
        ctx.index_memory.detach(resource.indices);
    }

    private free(resource: MeshletResource) {
        this.free_segments(resource);
        this.ctx!.model_memory.free(resource.model);
    }
}

export { ClearProgram, MeshletProgram };
export type { ClearContext, MeshletContext, MeshletResource, Meshlet };
