import { describe, it, expect } from "vitest";
import { Mat4, Quat, Transform, Vec3 } from "../core/math";

function expectVecClose(v: Vec3, expected: [number, number, number]) {
    expect(v.x).toBeCloseTo(expected[0]);
    expect(v.y).toBeCloseTo(expected[1]);
    expect(v.z).toBeCloseTo(expected[2]);
}

function transformPoint(m: Mat4, p: Vec3) {
    const d = m.data;
    return new Vec3(
        d[0] * p.x + d[4] * p.y + d[8] * p.z + d[12],
        d[1] * p.x + d[5] * p.y + d[9] * p.z + d[13],
        d[2] * p.x + d[6] * p.y + d[10] * p.z + d[14],
    );
}

describe("Vec3", () => {
    it("stores x, y, z", () => {
        const v = new Vec3(1, 2, 3);
        expect([v.x, v.y, v.z]).toEqual([1, 2, 3]);
    });

    it("cross follows the right-hand rule", () => {
        expectVecClose(new Vec3(1, 0, 0).cross(new Vec3(0, 1, 0)), [0, 0, 1]);
    });

    it("normalize gives unit length", () => {
        expect(new Vec3(3, 4, 0).normalize().length()).toBeCloseTo(1);
    });
});

describe("Mat4", () => {
    it("identity * m = m", () => {
        const m = Mat4.compose(new Vec3(1, 2, 3), new Quat(), new Vec3(2, 2, 2));
        expect(Array.from(Mat4.identity().multiply(m).data)).toEqual(Array.from(m.data));
    });

    it("stores translation in the last column (column-major)", () => {
        const m = Mat4.compose(new Vec3(5, 6, 7), new Quat(), new Vec3(1, 1, 1));
        expect([m.get(0, 3), m.get(1, 3), m.get(2, 3)]).toEqual([5, 6, 7]);
        expect(Array.from(m.data.slice(12, 15))).toEqual([5, 6, 7]);
    });
});

describe("camera matrices", () => {
    function clip(m: Mat4, p: Vec3) {
        const d = m.data;
        const x = d[0] * p.x + d[4] * p.y + d[8] * p.z + d[12];
        const y = d[1] * p.x + d[5] * p.y + d[9] * p.z + d[13];
        const z = d[2] * p.x + d[6] * p.y + d[10] * p.z + d[14];
        const w = d[3] * p.x + d[7] * p.y + d[11] * p.z + d[15];
        return { x: x / w, y: y / w, z: z / w };
    }

    it("lookAt moves the eye to the origin and the target onto -Z", () => {
        const view = Mat4.lookAt(new Vec3(0, -10, 0), new Vec3(0, 0, 0), new Vec3(0, 0, 1));
        expectVecClose(transformPoint(view, new Vec3(0, -10, 0)), [0, 0, 0]);
        expectVecClose(transformPoint(view, new Vec3(0, 0, 0)), [0, 0, -10]);
    });

    it("lookAt keeps world up pointing up on screen", () => {
        const view = Mat4.lookAt(new Vec3(0, -10, 0), new Vec3(0, 0, 0), new Vec3(0, 0, 1));
        expect(transformPoint(view, new Vec3(0, 0, 1)).y).toBeCloseTo(1);
    });

    it("perspective maps near to depth 0 and far to depth 1", () => {
        const proj = Mat4.perspective(Math.PI / 2, 1, 1, 100);
        expect(clip(proj, new Vec3(0, 0, -1)).z).toBeCloseTo(0);
        expect(clip(proj, new Vec3(0, 0, -100)).z).toBeCloseTo(1);
    });

    it("perspective with a 90 degree fov puts the frustum edge at x = 1", () => {
        const proj = Mat4.perspective(Math.PI / 2, 1, 1, 100);
        expect(clip(proj, new Vec3(5, 0, -5)).x).toBeCloseTo(1);
    });
});

describe("Transform", () => {
    it("default transform is identity", () => {
        expect(Array.from(new Transform().toMatrix().data)).toEqual(Array.from(Mat4.identity().data));
    });

    it("applies scale, then rotation, then translation", () => {
        const t = new Transform();
        t.scale = new Vec3(2, 2, 2);
        t.rotation = Quat.fromAxisAngle(new Vec3(0, 0, 1), Math.PI / 2);
        t.position = new Vec3(10, 0, 0);

        // (1,0,0) -> scale (2,0,0) -> rotate 90deg around Z (0,2,0) -> translate (10,2,0)
        expectVecClose(transformPoint(t.toMatrix(), new Vec3(1, 0, 0)), [10, 2, 0]);
    });
});
