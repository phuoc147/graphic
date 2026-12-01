import { describe, it, expect } from "vitest";
import { CpuMemory, RangeAllocator, SegmentAllocator } from "../core/memory";
import { BiMapStore, NameKG, OrderedBiMapStore } from "../core/helper";

describe("RangeAllocator", () => {
    it("hands out contiguous slots first-fit", () => {
        const allocator = new RangeAllocator(10);
        expect(allocator.alloc(4)).toEqual([{ offset: 0, length: 4 }]);
        expect(allocator.alloc(4)).toEqual([{ offset: 4, length: 4 }]);
        expect(allocator.alloc(4)).toBeNull();
    });

    it("reuses and merges freed ranges", () => {
        const allocator = new RangeAllocator(9);
        const a = allocator.alloc(3)!;
        const b = allocator.alloc(3)!;
        allocator.alloc(3);
        allocator.free(a);
        allocator.free(b);
        expect(allocator.alloc(6)).toEqual([{ offset: 0, length: 6 }]);
    });

    it("grow adds free space at the end", () => {
        const allocator = new RangeAllocator(4);
        allocator.alloc(4);
        allocator.grow(8);
        expect(allocator.alloc(4)).toEqual([{ offset: 4, length: 4 }]);
    });
});

describe("SegmentAllocator", () => {
    it("gives one merged slot from a fresh allocator", () => {
        expect(new SegmentAllocator(8).alloc(3)).toEqual([{ offset: 0, length: 3 }]);
    });

    it("may split a request over non-adjacent segments", () => {
        const allocator = new SegmentAllocator(4);
        const a = allocator.alloc(1)!;
        allocator.alloc(1);
        allocator.free(a);
        expect(allocator.alloc(2)).toEqual([{ offset: 0, length: 1 }, { offset: 2, length: 1 }]);
    });
});

describe("MemoryPointer over CpuMemory", () => {
    it("reads and writes whole elements", () => {
        const memory = new CpuMemory(new RangeAllocator(8), 1, 3);
        const pointer = memory.alloc(2);
        pointer.set_batch(0, [1, 2, 3, 4, 5, 6]);
        expect(Array.from(pointer.get(1))).toEqual([4, 5, 6]);
    });

    it("maps logical indices across segments with unit_size", () => {
        const memory = new CpuMemory(new SegmentAllocator(4), 2);
        const hole = memory.alloc(2);
        memory.alloc(2);
        memory.free(hole);
        const pointer = memory.alloc(4); // segment 0 again, then segment 2
        expect(pointer.contiguous).toBe(false);
        pointer.set_batch(0, [10, 11, 12, 13]);
        expect(Array.from(pointer.get_batch())).toEqual([10, 11, 12, 13]);
        expect(pointer.offset_of(2)).toBe(4);
    });

    it("grows when full and keeps old data", () => {
        const memory = new CpuMemory(new RangeAllocator(2));
        const a = memory.alloc(2);
        a.set_batch(0, [7, 8]);
        const b = memory.alloc(3);
        expect(b.length).toBe(3);
        expect(Array.from(a.get_batch())).toEqual([7, 8]);
    });

    it("resize keeps the first elements", () => {
        const memory = new CpuMemory(new RangeAllocator(16));
        const pointer = memory.alloc(3);
        pointer.set_batch(0, [1, 2, 3]);
        memory.resize(pointer, 5);
        expect(pointer.length).toBe(5);
        expect(Array.from(pointer.get_batch(0, 3))).toEqual([1, 2, 3]);
    });

    it("bumps version on every write", () => {
        const pointer = new CpuMemory(new RangeAllocator(4)).alloc(2);
        pointer.set(0, [1]);
        pointer.set_batch(0, [1, 2]);
        expect(pointer.version).toBe(2);
    });

    it("names pointers through the memory, not the pointer", () => {
        const memory = new CpuMemory(new RangeAllocator(8));
        const named = memory.alloc(2, "cube.positions");
        const unnamed = memory.alloc(2);
        expect(memory.get_pointer("cube.positions")).toBe(named);
        expect(memory.name_of(unnamed)).toBeDefined();
        expect(() => memory.alloc(1, "cube.positions")).toThrow();
    });

    it("lets two memories share one allocator", () => {
        const allocator = new SegmentAllocator(1);
        const a = new CpuMemory(allocator, 4);
        const b = new CpuMemory(allocator, 2);
        const slots = allocator.alloc(1)!;
        a.attach(slots, 4);
        b.attach(slots, 2);
        a.grow(4);
        b.grow(4);
        expect(a.data.length).toBe(16);
        expect(b.data.length).toBe(8);
    });
});

describe("stores", () => {
    it("BiMapStore.add returns the existing key for a stored value", () => {
        const store = new BiMapStore<number, object>();
        const value = {};
        expect(store.add(value)).toBe(store.add(value));
    });

    it("BiMapStore skips keys set explicitly", () => {
        const store = new BiMapStore<number, object>();
        store.set(0, {});
        expect(store.add({})).toBe(1);
    });

    it("NameKG makes string keys", () => {
        const store = new BiMapStore<string, object>(new NameKG("p"));
        store.set("p0", {});
        expect(store.add({})).toBe("p1");
    });

    it("OrderedBiMapStore follows insert index and move", () => {
        const store = new OrderedBiMapStore<number, string>();
        const a = store.add("a");
        store.add("b");
        store.add("c", 0);
        expect([...store.values()]).toEqual(["c", "a", "b"]);
        store.move(a, 2);
        expect([...store.values()]).toEqual(["c", "b", "a"]);
    });
});
