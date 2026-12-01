# Graphic Engine

A Blender-like 3D editor in the browser, built on WebGPU. A practice project for editor architecture and graphics algorithms.

Stack: Next.js + TypeScript. `routers/` is a sandbox for Next.js APIs, not part of the editor.

## Idea

- **Graphic programs.** What appears on the canvas is decided by a queue of programs, run in order every frame. Each program is like a small computer program: a shader source (GPU side) and a `run` function (CPU side), with its own data (`ctx`) and data shared with every program (`global_ctx`). Clearing the canvas, drawing meshes or simulating smoke are each just a program.
- **Objects hold only their own attributes.** How a program lays an object out on the GPU belongs to that program, and ids are issued by stores, not stored on the object.
- **Memory as variables.** A memory manages allocation; a pointer is a named variable and the API to reach its data, wherever that data lives (RAM, GPU, ...).
- **Segments.** The default mesh program splits meshes into self-contained segments (meshlets) and draws them all in one instanced draw, the shader pulling its own vertices.
- **Editor layer.** Actors hold editor logic and receive UI actions; an undo/redo system records commands.

The structure is in the class diagram: [class.mmd](class.mmd).

## Setup

```
pnpm install
pnpm dev
pnpm test
```

Keep `experimentalDecorators: true` in `tsconfig.json`: Next.js only supports legacy decorators.
