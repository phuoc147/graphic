import { BiMapStore, NameKG } from "./helper";

// Counted in allocator units; a memory turns units into elements with unit_size
interface MemorySlot {
    offset: number;
    length: number;
}

interface Allocator {
    readonly capacity: number;
    // null when there is not enough room; the caller grows and retries
    alloc(units: number): MemorySlot[] | null;
    free(slots: readonly MemorySlot[]): void;
    grow(capacity: number): void;
}

// One contiguous slot per request, first-fit; freed neighbours are merged
class RangeAllocator implements Allocator {
    capacity: number;
    private free_ranges: MemorySlot[]; // sorted by offset, never adjacent

    constructor(capacity: number) {
        this.capacity = capacity;
        this.free_ranges = capacity > 0 ? [{ offset: 0, length: capacity }] : [];
    }

    alloc(units: number): MemorySlot[] | null {
        if (units === 0) return [];
        for (let i = 0; i < this.free_ranges.length; i++) {
            const range = this.free_ranges[i];
            if (range.length < units) continue;
            const slot = { offset: range.offset, length: units };
            range.offset += units;
            range.length -= units;
            if (range.length === 0) this.free_ranges.splice(i, 1);
            return [slot];
        }
        return null;
    }

    free(slots: readonly MemorySlot[]) {
        for (const slot of slots) this.free_range(slot.offset, slot.length);
    }

    grow(capacity: number) {
        if (capacity <= this.capacity) return;
        const old_capacity = this.capacity;
        this.capacity = capacity;
        this.free_range(old_capacity, capacity - old_capacity);
    }

    private free_range(offset: number, length: number) {
        if (length === 0) return;
        let i = 0;
        while (i < this.free_ranges.length && this.free_ranges[i].offset < offset) i++;
        this.free_ranges.splice(i, 0, { offset, length });
        this.merge_at(i);
        if (i > 0) this.merge_at(i - 1);
    }

    private merge_at(i: number) {
        const a = this.free_ranges[i];
        const b = this.free_ranges[i + 1];
        if (b && a.offset + a.length === b.offset) {
            a.length += b.length;
            this.free_ranges.splice(i + 1, 1);
        }
    }
}

// Each unit is a segment; a request takes any free segments, not necessarily adjacent
class SegmentAllocator implements Allocator {
    capacity = 0;
    private free_segments: number[] = []; // popped from the end

    constructor(capacity: number) {
        this.grow(capacity);
    }

    alloc(units: number): MemorySlot[] | null {
        if (units > this.free_segments.length) return null;
        const slots: MemorySlot[] = [];
        for (let i = 0; i < units; i++) {
            const segment = this.free_segments.pop()!;
            const last = slots.at(-1);
            // Neighbouring segments become one slot, so a fresh allocator gives one slot
            if (last && last.offset + last.length === segment) {
                last.length++;
            } else {
                slots.push({ offset: segment, length: 1 });
            }
        }
        return slots;
    }

    free(slots: readonly MemorySlot[]) {
        for (const slot of slots) {
            for (let segment = slot.offset + slot.length - 1; segment >= slot.offset; segment--) {
                this.free_segments.push(segment);
            }
        }
    }

    grow(capacity: number) {
        if (capacity <= this.capacity) return;
        // New segments go under the existing free ones, high to low, so pop() hands out low segments first
        const fresh: number[] = [];
        for (let segment = capacity - 1; segment >= this.capacity; segment--) fresh.push(segment);
        this.free_segments = fresh.concat(this.free_segments);
        this.capacity = capacity;
    }
}

function units_of(slots: readonly MemorySlot[]): number {
    return slots.reduce((sum, slot) => sum + slot.length, 0);
}

function slice_of(values: ArrayLike<number>, from: number, to: number): ArrayLike<number> {
    if (ArrayBuffer.isView(values)) return (values as unknown as Float32Array).subarray(from, to);
    return Array.prototype.slice.call(values, from, to) as number[];
}

function join_arrays(parts: any[]): any {
    if (parts.length === 1) return parts[0];
    const total = parts.reduce((sum, part) => sum + part.length, 0);
    const ArrayType = (parts[0]?.constructor ?? Float32Array) as new (length: number) => any;
    const joined = new ArrayType(total);
    let at = 0;
    for (const part of parts) {
        joined.set(part, at);
        at += part.length;
    }
    return joined;
}

// The access API: same calls whatever memory is behind it. Indices count elements, not units.
// version grows on every write through the pointer, so readers can tell the data changed
class MemoryPointer {
    readonly memory: BaseMemory;
    slots: MemorySlot[];
    length: number;
    version = 0;

    constructor(memory: BaseMemory, slots: MemorySlot[], length: number) {
        this.memory = memory;
        this.slots = slots;
        this.length = length;
    }

    get contiguous(): boolean {
        return this.slots.length <= 1;
    }

    // Physical element ranges covering logical [index, index + count)
    runs(index: number, count: number): MemorySlot[] {
        if (index < 0 || index + count > this.length) {
            throw new RangeError(`Range ${index}..${index + count} is outside length ${this.length}`);
        }
        const unit = this.memory.unit_size;
        const runs: MemorySlot[] = [];
        let skip = index;
        let left = count;
        for (const slot of this.slots) {
            if (left === 0) break;
            const size = slot.length * unit;
            if (skip >= size) {
                skip -= size;
                continue;
            }
            const n = Math.min(size - skip, left);
            runs.push({ offset: slot.offset * unit + skip, length: n });
            left -= n;
            skip = 0;
        }
        return runs;
    }

    offset_of(index: number): number {
        return this.runs(index, 1)[0].offset;
    }

    get(index: number): any {
        return this.memory.read(this.offset_of(index), 1);
    }

    // One array of `count` elements, joined across slots; a Promise of it if the memory reads asynchronously
    get_batch(index = 0, count = this.length - index): any {
        const parts = this.runs(index, count).map((run) => this.memory.read(run.offset, run.length));
        if (parts.some((part) => part instanceof Promise)) return Promise.all(parts).then(join_arrays);
        return join_arrays(parts);
    }

    set(index: number, value: ArrayLike<number>) {
        this.memory.write(this.offset_of(index), value);
        this.version++;
    }

    // values holds whole elements back to back and may cross slots
    set_batch(index: number, values: ArrayLike<number>) {
        const stride = this.memory.stride;
        let from = 0;
        for (const run of this.runs(index, values.length / stride)) {
            const to = from + run.length * stride;
            this.memory.write(run.offset, slice_of(values, from, to));
            from = to;
        }
        this.version++;
    }
}

// Manages allocation and pointer names only; where data lives and how it is read or written is up to the child
abstract class BaseMemory {
    readonly allocator: Allocator;
    readonly unit_size: number; // elements per allocator unit
    readonly stride: number;    // numbers per element
    abstract data: any;
    protected pointers: BiMapStore<string, MemoryPointer> = new BiMapStore(new NameKG("p"));

    constructor(allocator: Allocator, unit_size = 1, stride = 1) {
        this.allocator = allocator;
        this.unit_size = unit_size;
        this.stride = stride;
    }

    // Elements at `offset` (physical), `count` of them; may return a Promise (e.g. GPU memory)
    abstract read(offset: number, count: number): any;
    // values holds whole elements, written from element `offset` (physical)
    abstract write(offset: number, values: ArrayLike<number>): void;
    // Make room for `units` allocator units; may be called when already big enough
    protected abstract grow_data(units: number): void;
    // Copy `count` elements; ranges never overlap
    protected abstract move_data(from: number, to: number, count: number): void;

    // name is optional; the memory makes one up when missing
    alloc(length: number, name?: string): MemoryPointer {
        if (name !== undefined && this.pointers.has(name)) throw new Error(`Pointer name "${name}" is already in use`);
        const units = Math.ceil(length / this.unit_size);
        return this.attach(this.alloc_units(units), length, name);
    }

    // Registers slots taken from the allocator elsewhere, e.g. one allocator shared by two memories
    attach(slots: MemorySlot[], length: number, name?: string): MemoryPointer {
        const pointer = new MemoryPointer(this, slots, length);
        if (name === undefined) {
            this.pointers.add(pointer);
        } else {
            if (this.pointers.has(name)) throw new Error(`Pointer name "${name}" is already in use`);
            this.pointers.set(name, pointer);
        }
        return pointer;
    }

    // Forgets the pointer without freeing its slots
    detach(pointer: MemoryPointer) {
        this.pointers.remove_value(pointer);
        pointer.slots = [];
        pointer.length = 0;
    }

    free(pointer: MemoryPointer) {
        this.allocator.free(pointer.slots);
        this.detach(pointer);
    }

    // Keeps the first min(old, new) elements; the pointer may move.
    // Do not use on memories that share an allocator: it would break their pairing
    resize(pointer: MemoryPointer, length: number) {
        const units = Math.ceil(length / this.unit_size);
        if (units === units_of(pointer.slots)) {
            pointer.length = length;
            pointer.version++;
            return;
        }
        const target = new MemoryPointer(this, this.alloc_units(units), length);
        let position = 0;
        for (const source of pointer.runs(0, Math.min(length, pointer.length))) {
            let consumed = 0;
            for (const run of target.runs(position, source.length)) {
                this.move_data(source.offset + consumed, run.offset, run.length);
                consumed += run.length;
            }
            position += source.length;
        }
        this.allocator.free(pointer.slots);
        pointer.slots = target.slots;
        pointer.length = length;
        pointer.version++;
    }

    get_pointer(name: string): MemoryPointer | undefined {
        return this.pointers.get(name);
    }

    name_of(pointer: MemoryPointer): string | undefined {
        return this.pointers.r_get(pointer);
    }

    // Grows the allocator if needed, then the data to match; safe for memories sharing an allocator
    grow(units: number) {
        if (this.allocator.capacity < units) this.allocator.grow(units);
        this.grow_data(this.allocator.capacity);
    }

    protected alloc_units(units: number): MemorySlot[] {
        let slots = this.allocator.alloc(units);
        if (!slots) {
            this.grow(Math.max(this.allocator.capacity * 2, this.allocator.capacity + units));
            slots = this.allocator.alloc(units)!;
        }
        return slots;
    }
}

type NumberArray = Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>;
type NumberArrayType = new (length: number) => NumberArray;

class CpuMemory extends BaseMemory {
    data: NumberArray;
    private array_type: NumberArrayType;

    constructor(allocator: Allocator, unit_size = 1, stride = 1, array_type: NumberArrayType = Float32Array) {
        super(allocator, unit_size, stride);
        this.array_type = array_type;
        this.data = new array_type(allocator.capacity * unit_size * stride);
    }

    read(offset: number, count: number): NumberArray {
        return this.data.slice(offset * this.stride, (offset + count) * this.stride);
    }

    write(offset: number, values: ArrayLike<number>) {
        this.data.set(values, offset * this.stride);
    }

    protected grow_data(units: number) {
        const size = units * this.unit_size * this.stride;
        if (size <= this.data.length) return;
        const data = new this.array_type(size);
        data.set(this.data);
        this.data = data;
    }

    protected move_data(from: number, to: number, count: number) {
        const s = this.stride;
        this.data.copyWithin(to * s, from * s, (from + count) * s);
    }
}

export { RangeAllocator, SegmentAllocator, MemoryPointer, BaseMemory, CpuMemory, units_of };
export type { MemorySlot, Allocator, NumberArray, NumberArrayType };
