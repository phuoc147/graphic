import { BiMapStore, OrderedBiMapStore } from "./helper";
import { Mat4, Transform, Vec3 } from "./math";
import type { BaseMemory, MemoryPointer } from "./memory";

// Plain geometry, e.g. what createCube() returns; create_mesh copies it into memory
// <ArrayBuffer>: WebGPU uploads reject SharedArrayBuffer-backed arrays
interface GraphicData {
    positions: Float32Array<ArrayBuffer>; // xyz per vertex
    normals: Float32Array<ArrayBuffer>;   // xyz per vertex
    uvs: Float32Array<ArrayBuffer>;       // uv per vertex
    colors?: Float32Array<ArrayBuffer>;   // rgba per vertex
    indices: Uint32Array<ArrayBuffer>;    // 3 per triangle, counter-clockwise = front face
}

// Holds only its own attributes; ids are issued by the engine's store (engine.object_id)
class GraphicObject {
    private static next_type = 0;
    private static types = new Map<Function, number>();

    static get TYPE(): number {
        if (!GraphicObject.types.has(this)) {
            GraphicObject.types.set(this, GraphicObject.next_type++);
        }
        return GraphicObject.types.get(this)!;
    }

    transform: Transform = new Transform();
}

// Attributes reached through pointers, whatever memory they live in
class MeshObject extends GraphicObject {
    positions: MemoryPointer; // xyz per vertex
    normals: MemoryPointer;   // xyz per vertex
    uvs: MemoryPointer;       // uv per vertex
    indices: MemoryPointer;   // 3 per triangle

    constructor(positions: MemoryPointer, normals: MemoryPointer, uvs: MemoryPointer, indices: MemoryPointer) {
        super();
        this.positions = positions;
        this.normals = normals;
        this.uvs = uvs;
        this.indices = indices;
    }
}

class Camera {
    eye = new Vec3(7, -7, 5);
    target = new Vec3(0, 0, 0);
    up = new Vec3(0, 0, 1);
    fov_y = Math.PI / 4;
    near = 0.1;
    far = 1000;

    view_projection(aspect: number): Mat4 {
        const view = Mat4.lookAt(this.eye, this.target, this.up);
        return Mat4.perspective(this.fov_y, aspect, this.near, this.far).multiply(view);
    }
}

// Shared by every program
interface GlobalContext {
    screen: { width: number; height: number };
    camera: Camera;
    time: number;  // seconds
    delta: number; // seconds since the previous drawn frame
    memories: BiMapStore<string, BaseMemory>;
}

/* A small computer program: GPU half = source, CPU half = run().
   ctx is its own data; data shared with other programs lives in engine.global_ctx.
   attach_object / detach_object let it build and free its own GPU form of an object. */
abstract class GraphicProgram<Ctx = unknown, E extends GraphicEngine = GraphicEngine> {
    name: string;
    source: string;
    ctx: Ctx;
    objects: OrderedBiMapStore<number, GraphicObject> = new OrderedBiMapStore();

    constructor(name: string, source: string, ctx: Ctx) {
        this.name = name;
        this.source = source;
        this.ctx = ctx;
    }

    // Once, when added to the engine
    setup(_engine: E) {}
    // Every drawn frame, in queue order
    abstract run(engine: E): void;
    // Once, when removed from the engine
    release(_engine: E) {}
    attach_object(_engine: E, _object: GraphicObject) {}
    detach_object(_engine: E, _object: GraphicObject) {}
}

// Method decorator: the change shows on the next frame. Works on the engine and on anything with an `engine` field (actors)
function redraw(_target: object, _key: string, descriptor: PropertyDescriptor) {
    const original = descriptor.value as (...args: any[]) => unknown;
    descriptor.value = function (this: any, ...args: any[]) {
        const result = original.apply(this, args);
        const engine: GraphicEngine | null | undefined = this instanceof GraphicEngine ? this : this.engine;
        const mark = () => engine?.request_redraw();
        if (result instanceof Promise) return result.finally(mark);
        mark();
        return result;
    };
}

// render(): only when needs_redraw; begin_frame, program.run() in queue order, end_frame
abstract class GraphicEngine<G extends GlobalContext = GlobalContext> {
    static redraw = redraw;

    canvas: HTMLCanvasElement;
    abstract global_ctx: G;
    needs_redraw = true;
    protected is_loaded = false;

    protected program_store: OrderedBiMapStore<number, GraphicProgram<any, any>> = new OrderedBiMapStore();
    protected object_store: BiMapStore<number, GraphicObject> = new BiMapStore();
    private object_programs: Map<GraphicObject, GraphicProgram<any, any>> = new Map();
    private last_time: number | null = null;

    constructor(canvas: HTMLCanvasElement) {
        this.canvas = canvas;
    }

    abstract load(): Promise<void>;
    abstract resize(width: number, height: number): void;
    protected abstract begin_frame(): void;
    protected abstract end_frame(): void;
    // Drop whatever the engine cached for the program (pipelines, buffers)
    protected on_program_removed(_program: GraphicProgram<any, any>) {}

    // ---- Programs ----

    // In queue order
    programs(): IterableIterator<GraphicProgram<any, any>> {
        return this.program_store.values();
    }

    program_id(program: GraphicProgram<any, any>): number | undefined {
        return this.program_store.r_get(program);
    }

    // Inserts at index (default: end of the queue) and runs program.setup; does nothing if already queued
    @redraw
    add_program(program: GraphicProgram<any, any>, index?: number) {
        if (this.program_store.has_value(program)) return;
        if (!this.is_loaded) throw new Error(`Load the engine before adding program "${program.name}"`);
        this.program_store.add(program, index);
        program.setup(this);
    }

    @redraw
    move_program(program: GraphicProgram<any, any>, index: number) {
        const key = this.program_store.r_get(program);
        if (key === undefined) throw new Error(`Program "${program.name}" is not in the queue`);
        this.program_store.move(key, index);
    }

    // Its objects stay in the engine, unassigned
    @redraw
    remove_program(program: GraphicProgram<any, any>) {
        if (!this.program_store.has_value(program)) return;
        for (const object of Array.from(program.objects.values())) this.unassign_program(object);
        program.release(this);
        this.on_program_removed(program);
        this.program_store.remove_value(program);
    }

    // ---- Objects ----

    objects(): IterableIterator<GraphicObject> {
        return this.object_store.values();
    }

    object_id(object: GraphicObject): number | undefined {
        return this.object_store.r_get(object);
    }

    get_object(id: number): GraphicObject | undefined {
        return this.object_store.get(id);
    }

    // id: re-add under a known id (undo); otherwise the store issues one
    @redraw
    add_object(object: GraphicObject, program: GraphicProgram<any, any> | null, id?: number): number {
        let key = this.object_store.r_get(object);
        if (key === undefined) {
            if (id !== undefined) {
                if (this.object_store.has(id)) throw new Error(`Object id ${id} is already in use`);
                this.object_store.set(id, object);
                key = id;
            } else {
                key = this.object_store.add(object);
            }
        }
        if (program) this.assign_program(object, program);
        return key;
    }

    // Read object_id / get_program first if the object will be re-added (undo)
    @redraw
    remove_object(object: GraphicObject) {
        this.unassign_program(object);
        this.object_store.remove_value(object);
    }

    @redraw
    assign_program(object: GraphicObject, program: GraphicProgram<any, any>) {
        if (!this.object_store.has_value(object)) {
            throw new Error("The object is not in the engine; call add_object first");
        }
        if (this.object_programs.get(object) === program) return;
        this.add_program(program);
        this.unassign_program(object);
        program.objects.add(object);
        this.object_programs.set(object, program);
        program.attach_object(this, object);
    }

    @redraw
    unassign_program(object: GraphicObject) {
        const program = this.object_programs.get(object);
        if (!program) return;
        program.detach_object(this, object);
        program.objects.remove_value(object);
        this.object_programs.delete(object);
    }

    get_program(object: GraphicObject): GraphicProgram<any, any> | undefined {
        return this.object_programs.get(object);
    }

    // ---- Frame ----

    request_redraw() {
        this.needs_redraw = true;
    }

    render() {
        if (!this.is_loaded) return;
        if (this.sync_canvas_size()) {
            this.resize(this.canvas.width, this.canvas.height);
            this.needs_redraw = true;
        }
        if (!this.needs_redraw) return;
        this.needs_redraw = false;

        const frame = this.global_ctx;
        const now = performance.now() / 1000;
        frame.delta = this.last_time === null ? 0 : now - this.last_time;
        frame.time = now;
        this.last_time = now;

        this.begin_frame();
        for (const program of this.program_store.values()) program.run(this);
        this.end_frame();
    }

    // Keeps the drawing buffer at the displayed size, otherwise it stays 300x150 and gets stretched
    protected sync_canvas_size(): boolean {
        const width = Math.max(1, Math.floor(this.canvas.clientWidth * devicePixelRatio));
        const height = Math.max(1, Math.floor(this.canvas.clientHeight * devicePixelRatio));
        if (width === this.canvas.width && height === this.canvas.height) return false;
        this.canvas.width = width;
        this.canvas.height = height;
        return true;
    }
}

type EngineCreator = (canvas: HTMLCanvasElement) => GraphicEngine;

class GraphicEngineFactory {
    private creators: Map<string, EngineCreator> = new Map();

    // Overwrites silently, so a hot reload of the engine module can register again
    register(name: string, creator: EngineCreator) {
        this.creators.set(name, creator);
    }

    create(name: string, canvas: HTMLCanvasElement): GraphicEngine {
        const creator = this.creators.get(name);
        if (!creator) throw new Error(`No engine registered as "${name}"; import its module first`);
        return creator(canvas);
    }
}

const engine_factory = new GraphicEngineFactory();

export { GraphicObject, MeshObject, Camera, GraphicProgram, GraphicEngine, GraphicEngineFactory, engine_factory, redraw };
export type { GraphicData, GlobalContext, EngineCreator };
