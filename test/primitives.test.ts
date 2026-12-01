import { describe, it, expect } from "vitest";
import type { GraphicData } from "../core/base";
import { createCube, createPlane } from "../core/graphic_object";
import { Vec3 } from "../core/math";

function vertex(array: Float32Array, i: number) {
    return new Vec3(array[i * 3], array[i * 3 + 1], array[i * 3 + 2]);
}

function triangles(mesh: GraphicData) {
    const result = [];
    for (let t = 0; t < mesh.indices.length; t += 3) {
        const [a, b, c] = [mesh.indices[t], mesh.indices[t + 1], mesh.indices[t + 2]];
        result.push({
            p: [vertex(mesh.positions, a), vertex(mesh.positions, b), vertex(mesh.positions, c)],
            n: vertex(mesh.normals, a),
        });
    }
    return result;
}

function expectValidMesh(mesh: GraphicData) {
    const vertexCount = mesh.positions.length / 3;
    expect(mesh.normals.length).toBe(vertexCount * 3);
    expect(mesh.uvs.length).toBe(vertexCount * 2);
    expect(mesh.indices.length % 3).toBe(0);
    for (const index of mesh.indices) {
        expect(index).toBeLessThan(vertexCount);
    }
}

// The winding (p0 -> p1 -> p2) must be counter-clockwise when seen from the side the normal points to
function expectWindingMatchesNormals(mesh: GraphicData) {
    for (const { p, n } of triangles(mesh)) {
        const geometric = p[1].sub(p[0]).cross(p[2].sub(p[0])).normalize();
        expect(geometric.dot(n)).toBeCloseTo(1);
    }
}

function bounds(mesh: GraphicData) {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < mesh.positions.length; i++) {
        const axis = i % 3;
        min[axis] = Math.min(min[axis], mesh.positions[i]);
        max[axis] = Math.max(max[axis], mesh.positions[i]);
    }
    return { min, max };
}

describe("createPlane", () => {
    it("has 4 vertices and 2 triangles", () => {
        const plane = createPlane();
        expectValidMesh(plane);
        expect(plane.positions.length / 3).toBe(4);
        expect(plane.indices.length).toBe(6);
    });

    it("faces +Z", () => {
        const plane = createPlane();
        for (let i = 0; i < 4; i++) {
            const n = vertex(plane.normals, i);
            expect([n.x, n.y, n.z]).toEqual([0, 0, 1]);
        }
        expectWindingMatchesNormals(plane);
    });

    it("is centered and sized by width / height", () => {
        const { min, max } = bounds(createPlane(4, 6));
        expect(min).toEqual([-2, -3, 0]);
        expect(max).toEqual([2, 3, 0]);
    });
});

describe("createCube", () => {
    it("has 24 vertices and 12 triangles", () => {
        const cube = createCube();
        expectValidMesh(cube);
        expect(cube.positions.length / 3).toBe(24);
        expect(cube.indices.length).toBe(36);
    });

    it("has triangles wound to match their normals", () => {
        expectWindingMatchesNormals(createCube());
    });

    it("has every normal pointing outward", () => {
        for (const { p, n } of triangles(createCube())) {
            const center = p[0].add(p[1]).add(p[2]).scale(1 / 3);
            expect(center.dot(n)).toBeGreaterThan(0);
        }
    });

    it("has one face per axis direction", () => {
        const cube = createCube();
        const directions = new Set<string>();
        for (let i = 0; i < 24; i++) {
            const n = vertex(cube.normals, i);
            directions.add(`${n.x},${n.y},${n.z}`);
        }
        expect(directions.size).toBe(6);
    });

    it("spans -size/2 .. size/2", () => {
        const { min, max } = bounds(createCube(3));
        expect(min).toEqual([-1.5, -1.5, -1.5]);
        expect(max).toEqual([1.5, 1.5, 1.5]);
    });
});
