import { Scene } from "./base";
import { Camera } from "./engine";
import type { GraphicEngine } from "./engine";
import { CpuMemory, RangeAllocator } from "./memory";
import { ClearProgram, MeshletProgram } from "./webgpu/program";
import type { WebGPUEngine } from "./webgpu/engine";
import { Vec3 } from "./math";

const GEOMETRY_CAPACITY = 1 << 20;

// Data shared by every program: the camera and the memories that hold scene geometry
function setup_global_ctx(engine: GraphicEngine) {
    const ctx = engine.global_ctx;

    const camera = new Camera();
    camera.eye = new Vec3(7, -7, 5);
    camera.target = new Vec3(0, 0, 0);
    ctx.camera = camera;

    ctx.memories.set("geometry", new CpuMemory(new RangeAllocator(GEOMETRY_CAPACITY)));
    ctx.memories.set("geometry_indices", new CpuMemory(new RangeAllocator(GEOMETRY_CAPACITY), 1, 1, Uint32Array));
}

// Queue order is run order: clear the canvas, then draw the meshes.
// Returns the programs so the caller knows where to assign objects
function setup_default(engine: GraphicEngine) {
    setup_global_ctx(engine);
    const clear = new ClearProgram();
    const meshes = new MeshletProgram();
    engine.add_program(clear);
    engine.add_program(meshes);
    return { clear, meshes };
}

type Setup<T> = (engine: WebGPUEngine) => T;

// Load first: program.setup needs the GPU device
async function create_graphic<T>(canvas: HTMLCanvasElement, setup: Setup<T>, engine_name = "webgpu") {
    const scene = new Scene(canvas, engine_name);
    await scene.load();
    const programs = setup(scene.engine as WebGPUEngine);
    requestAnimationFrame(scene.update);
    return { scene, programs };
}

export { setup_global_ctx, setup_default, create_graphic };
export type { Setup };
