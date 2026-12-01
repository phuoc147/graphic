import { describe, it, expect } from "vitest";
import { MeshletBuilder, VERTEX_STRIDE } from "../core/meshlet";
import { createCube, createPlane } from "../core/graphic_object";

// Each triangle as 9 position numbers, from the source mesh or from meshlets
function source_triangles(data: ReturnType<typeof createCube>) {
    const out: number[][] = [];
    for (let t = 0; t < data.indices.length; t += 3) {
        out.push([0, 1, 2].flatMap((k) => Array.from(data.positions.subarray(data.indices[t + k] * 3, data.indices[t + k] * 3 + 3))));
    }
    return out;
}

describe("MeshletBuilder", () => {
    it("respects the vertex and triangle limits", () => {
        const meshlets = new MeshletBuilder(8, 4).build(createCube());
        for (const m of meshlets) {
            expect(m.vertex_count).toBeLessThanOrEqual(8);
            expect(m.triangle_count).toBeLessThanOrEqual(4);
            expect(m.vertices.length).toBe(m.vertex_count * VERTEX_STRIDE);
        }
    });

    it("keeps indices local to the meshlet", () => {
        for (const m of new MeshletBuilder(8, 4).build(createCube())) {
            for (const index of m.indices) expect(index).toBeLessThan(m.vertex_count);
        }
    });

    it("keeps every triangle, in order, with the same positions", () => {
        const cube = createCube();
        const rebuilt = new MeshletBuilder(8, 4).build(cube).flatMap((m) => {
            const out: number[][] = [];
            for (let t = 0; t < m.indices.length; t += 3) {
                out.push([0, 1, 2].flatMap((k) => {
                    const base = m.indices[t + k] * VERTEX_STRIDE;
                    return Array.from(m.vertices.subarray(base, base + 3));
                }));
            }
            return out;
        });
        expect(rebuilt).toEqual(source_triangles(cube));
    });

    it("fits a small mesh into one meshlet", () => {
        const meshlets = new MeshletBuilder().build(createPlane());
        expect(meshlets.length).toBe(1);
        expect(meshlets[0].triangle_count).toBe(2);
    });
});
