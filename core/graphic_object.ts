/** DEFINE BASIC OBJECTS */

import { MeshObject } from "./engine";
import type { GlobalContext, GraphicData } from "./engine";
import type { BaseMemory } from "./memory";
import { Vec3 } from "./math";

// World convention (same as Blender): right-handed, Z up, counter-clockwise triangles face front

class MeshBuilder {
    
    positions: number[] = [];
    normals: number[] = [];
    uvs: number[] = [];
    indices: number[] = [];

    get vertexCount() {
        return this.positions.length / 3;
    }

    // Quad spanning corner -> corner + u + v; the face normal is u x v
    addQuad(corner: Vec3, u: Vec3, v: Vec3) {
        const normal = u.cross(v).normalize();
        const base = this.vertexCount;
        const corners = [corner, corner.add(u), corner.add(u).add(v), corner.add(v)];
        const uvs = [0, 0, 1, 0, 1, 1, 0, 1];

        for (const p of corners) {
            this.positions.push(p.x, p.y, p.z);
            this.normals.push(normal.x, normal.y, normal.z);
        }
        this.uvs.push(...uvs);
        this.indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }

    build(): GraphicData {
        return {
            positions: new Float32Array(this.positions),
            normals: new Float32Array(this.normals),
            uvs: new Float32Array(this.uvs),
            indices: new Uint32Array(this.indices),
        };
    }
}

// Lies on the XY plane, facing +Z, centered at the origin
function createPlane(width = 2, height = 2): GraphicData {
    const builder = new MeshBuilder();
    builder.addQuad(
        new Vec3(-width / 2, -height / 2, 0),
        new Vec3(width, 0, 0),
        new Vec3(0, height, 0),
    );
    return builder.build();
}

// 24 vertices (4 per face) because each face needs its own flat normal
function createCube(size = 2): GraphicData {
    const s = size;
    const h = size / 2;
    const builder = new MeshBuilder();
    builder.addQuad(new Vec3(h, -h, -h), new Vec3(0, s, 0), new Vec3(0, 0, s));   // +X
    builder.addQuad(new Vec3(-h, h, -h), new Vec3(0, -s, 0), new Vec3(0, 0, s));  // -X
    builder.addQuad(new Vec3(h, h, -h), new Vec3(-s, 0, 0), new Vec3(0, 0, s));   // +Y
    builder.addQuad(new Vec3(-h, -h, -h), new Vec3(s, 0, 0), new Vec3(0, 0, s));  // -Y
    builder.addQuad(new Vec3(-h, -h, h), new Vec3(s, 0, 0), new Vec3(0, s, 0));   // +Z
    builder.addQuad(new Vec3(-h, h, -h), new Vec3(s, 0, 0), new Vec3(0, -s, 0));  // -Z
    return builder.build();
}

// Copies the data into the shared memories set up by setup_global_ctx; the object keeps only pointers
function create_mesh(global_ctx: GlobalContext, data: GraphicData): MeshObject {
    const floats = global_ctx.memories.get("geometry");
    const ints = global_ctx.memories.get("geometry_indices");
    if (!floats || !ints) {
        throw new Error('create_mesh needs the "geometry" and "geometry_indices" memories; run setup_global_ctx first');
    }
    const pointer = (memory: BaseMemory, values: ArrayLike<number>) => {
        const p = memory.alloc(values.length);
        p.set_batch(0, values);
        return p;
    };
    return new MeshObject(
        pointer(floats, data.positions),
        pointer(floats, data.normals),
        pointer(floats, data.uvs),
        pointer(ints, data.indices),
    );
}

export { MeshBuilder, createPlane, createCube, create_mesh };
