import type { MeshObject } from "./engine";

// Interleaved vertex: position xyz, normal xyz, uv
const VERTEX_STRIDE = 8;

interface MeshAttributes {
    positions: ArrayLike<number>;
    normals: ArrayLike<number>;
    uvs: ArrayLike<number>;
    indices: ArrayLike<number>;
}

// A self-contained piece of a mesh: indices are local, 0..vertex_count-1
interface MeshletData {
    vertices: Float32Array<ArrayBuffer>; // vertex_count * VERTEX_STRIDE
    indices: Uint32Array<ArrayBuffer>;   // triangle_count * 3
    vertex_count: number;
    triangle_count: number;
}

// Greedy: takes triangles in order and starts a new meshlet when either limit would be passed.
// Vertices on a meshlet border are copied into every meshlet that uses them
class MeshletBuilder {
    max_vertices: number;
    max_triangles: number;

    constructor(max_vertices = 64, max_triangles = 124) {
        this.max_vertices = max_vertices;
        this.max_triangles = max_triangles;
    }

    build(mesh: MeshAttributes): MeshletData[] {
        const meshlets: MeshletData[] = [];
        let local = new Map<number, number>(); // mesh vertex -> meshlet vertex
        let vertices: number[] = [];
        let indices: number[] = [];

        const close = () => {
            if (indices.length === 0) return;
            meshlets.push({
                vertices: new Float32Array(vertices),
                indices: new Uint32Array(indices),
                vertex_count: local.size,
                triangle_count: indices.length / 3,
            });
            local = new Map();
            vertices = [];
            indices = [];
        };

        for (let t = 0; t < mesh.indices.length; t += 3) {
            const triangle = [mesh.indices[t], mesh.indices[t + 1], mesh.indices[t + 2]];
            const added = new Set(triangle.filter((v) => !local.has(v))).size;
            if (local.size + added > this.max_vertices || indices.length / 3 + 1 > this.max_triangles) close();

            for (const v of triangle) {
                let index = local.get(v);
                if (index === undefined) {
                    index = local.size;
                    local.set(v, index);
                    vertices.push(
                        mesh.positions[v * 3], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2],
                        mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2],
                        mesh.uvs[v * 2], mesh.uvs[v * 2 + 1],
                    );
                }
                indices.push(index);
            }
        }
        close();
        return meshlets;
    }

    build_mesh(mesh: MeshObject): MeshletData[] {
        return this.build({
            positions: mesh.positions.get_batch(),
            normals: mesh.normals.get_batch(),
            uvs: mesh.uvs.get_batch(),
            indices: mesh.indices.get_batch(),
        });
    }
}

export { MeshletBuilder, VERTEX_STRIDE };
export type { MeshletData, MeshAttributes };
