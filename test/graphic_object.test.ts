import { describe, it, expect } from "vitest";
import { GraphicObject } from "../core/engine";

class Cube extends GraphicObject {}
class Sphere extends GraphicObject {}
class RoundedCube extends Cube {}

// TYPE ids are assigned lazily in first-access order, so tests compare ids instead of asserting exact numbers
describe("GraphicObject.TYPE", () => {
    it("gives a subclass a numeric type", () => {
        expect(typeof Cube.TYPE).toBe("number");
    });

    it("returns the same type on every access", () => {
        expect(Cube.TYPE).toBe(Cube.TYPE);
    });

    it("gives different subclasses different types", () => {
        expect(Cube.TYPE).not.toBe(Sphere.TYPE);
    });

    it("gives a subclass a different type than the base class", () => {
        expect(Cube.TYPE).not.toBe(GraphicObject.TYPE);
    });

    it("gives a nested subclass its own type", () => {
        expect(RoundedCube.TYPE).not.toBe(Cube.TYPE);
    });

    it("can be read from an instance through its constructor", () => {
        const cube = new Cube();

        const ctor = cube.constructor as typeof GraphicObject;
        expect(ctor.TYPE).toBe(Cube.TYPE);
    });

    it("never hands out the same type twice", () => {
        const types = [GraphicObject, Cube, Sphere, RoundedCube].map((c) => c.TYPE);
        console.log("GraphicObject types:", types);
        expect(new Set(types).size).toBe(types.length);
    });
});
