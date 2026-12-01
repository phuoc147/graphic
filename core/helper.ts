interface KeyGenerator<T> {
    gen_key(map: BiMap<any, T>, value: T): any;
}

// Skips keys already taken, so values set under an explicit key (undo re-add) never collide
class IncrementalKG implements KeyGenerator<unknown> {
    private counter: number;

    constructor(start = 0) {
        this.counter = start;
    }

    gen_key(map: BiMap<any, unknown>): number {
        while (map.has(this.counter)) this.counter++;
        return this.counter++;
    }
}

// String keys "<prefix>0", "<prefix>1", ...; skips names already taken
class NameKG implements KeyGenerator<unknown> {
    private counter = 0;
    private prefix: string;

    constructor(prefix = "") {
        this.prefix = prefix;
    }

    gen_key(map: BiMap<any, unknown>): string {
        while (map.has(`${this.prefix}${this.counter}`)) this.counter++;
        return `${this.prefix}${this.counter++}`;
    }
}

// One key per value and one value per key, so a value can be looked up from either side
class BiMap<K, V> {
    protected kv: Map<K, V> = new Map();
    protected vk: Map<V, K> = new Map();

    set(key: K, value: V) {
        const old_key = this.vk.get(value);
        if (old_key !== undefined && old_key !== key) {
            throw new Error(`Value is already stored under key ${String(old_key)}`);
        }
        const old_value = this.kv.get(key);
        if (old_value !== undefined) this.vk.delete(old_value);
        this.kv.set(key, value);
        this.vk.set(value, key);
    }

    get(key: K): V | undefined {
        return this.kv.get(key);
    }

    r_get(value: V): K | undefined {
        return this.vk.get(value);
    }

    has(key: K): boolean {
        return this.kv.has(key);
    }

    has_value(value: V): boolean {
        return this.vk.has(value);
    }

    remove(key: K) {
        const value = this.kv.get(key);
        if (value === undefined) return;
        this.kv.delete(key);
        this.vk.delete(value);
    }

    remove_value(value: V) {
        const key = this.vk.get(value);
        if (key !== undefined) this.remove(key);
    }

    clear() {
        for (const key of Array.from(this.keys())) this.remove(key);
    }

    keys(): IterableIterator<K> {
        return this.kv.keys();
    }

    values(): IterableIterator<V> {
        return this.kv.values();
    }

    get size() {
        return this.kv.size;
    }
}

class BiMapStore<K, V> extends BiMap<K, V> {
    protected key_generator: KeyGenerator<V>;

    constructor(key_generator: KeyGenerator<V> = new IncrementalKG()) {
        super();
        this.key_generator = key_generator;
    }

    set_kg(key_generator: KeyGenerator<V>) {
        this.key_generator = key_generator;
    }

    // Returns the existing key if the value is already stored
    add(value: V): K {
        const existing = this.r_get(value);
        if (existing !== undefined) return existing;
        const key = this.next_key(value);
        this.set(key, value);
        return key;
    }

    protected next_key(value: V): K {
        const key = this.key_generator.gen_key(this, value) as K;
        if (this.kv.has(key)) throw new Error(`Key ${String(key)} is already in use`);
        return key;
    }
}

// values() and keys() follow the order, which add(value, index) and move() control
class OrderedBiMapStore<K, V> extends BiMapStore<K, V> {
    private order: K[] = [];

    override set(key: K, value: V, index = this.order.length) {
        const is_new = !this.kv.has(key);
        super.set(key, value);
        if (is_new) this.order.splice(index, 0, key);
    }

    override add(value: V, index = this.order.length): K {
        const existing = this.r_get(value);
        if (existing !== undefined) return existing;
        const key = this.next_key(value);
        this.set(key, value, index);
        return key;
    }

    override remove(key: K) {
        if (!this.kv.has(key)) return;
        super.remove(key);
        this.order.splice(this.order.indexOf(key), 1);
    }

    move(key: K, index: number) {
        const from = this.order.indexOf(key);
        if (from === -1) throw new Error(`Key ${String(key)} is not in the store`);
        this.order.splice(from, 1);
        this.order.splice(index, 0, key);
    }

    index_of(key: K): number {
        return this.order.indexOf(key);
    }

    override keys(): IterableIterator<K> {
        return this.order.values();
    }

    override *values(): IterableIterator<V> {
        for (const key of this.order) yield this.kv.get(key)!;
    }
}

export { IncrementalKG, NameKG, BiMap, BiMapStore, OrderedBiMapStore };
export type { KeyGenerator };
