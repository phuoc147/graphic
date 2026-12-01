// Registers the "webgpu" engine in engine_factory
import "./webgpu/engine";
import { UndoRedoSystem, isUrCommand } from "./undo_redo";
import { BiMapStore } from "./helper";
import { Camera, GraphicEngine, GraphicObject, GraphicProgram, MeshObject, engine_factory } from "./engine";
import type { GlobalContext, GraphicData } from "./engine";

/* Define action to modify the graphic scene */
interface GraphicAction {
    name: string;
    func: (...args: any[]) => void;
    params: any[];
}

const FRAME_KEYS = Symbol("frame_keys");

type FrameEntry = { name: string; key: string };
type ActorPrototype = GraphicActor & { [FRAME_KEYS]?: FrameEntry[] };

// Its id is issued by GraphicActionRunner (runner.actor_id); name is chosen by whoever creates it
class GraphicActor {
    name: string;
    frame_sets: GraphicAction[] = [];
    queued_sets: GraphicAction[] = [];
    engine: GraphicEngine | null = null;
    scene: Scene | null = null;

    constructor(name: string) {
        this.name = name;
        const entries = (Object.getPrototypeOf(this) as ActorPrototype)[FRAME_KEYS] ?? [];
        for (const { name, key } of entries) {
            const method = (this as any)[key] as (...args: any[]) => void;
            if (isUrCommand(method)) {
                throw new Error(`"${key}" cannot be both @frame and @urcommand`);
            }
            this.frame_sets.push({ name, func: method.bind(this), params: [] });
        }
    }

    // Returns true if any queued action ran
    run(): boolean {
        for (const executor of this.frame_sets) {
            executor.func(...executor.params);
        }
        // Swap first so actions queued during execution run next frame
        const queue = this.queued_sets;
        this.queued_sets = [];
        for (const executor of queue) {
            executor.func(...executor.params);
        }
        return queue.length > 0;
    }

    queueExecutor(executor: GraphicAction) {
        this.queued_sets.push(executor);
    }

    // Registered once per instance, called every frame
    static frame(name: string) {
        return function (target: GraphicActor, propertyKey: string, _descriptor: PropertyDescriptor) {
            const proto = target as ActorPrototype;
            if (!Object.hasOwn(proto, FRAME_KEYS)) {
                proto[FRAME_KEYS] = [...(proto[FRAME_KEYS] ?? [])];
            }
            proto[FRAME_KEYS]!.push({ name, key: propertyKey });
        };
    }
}

class GraphicActionRunner {
    engine: GraphicEngine;
    private actors: BiMapStore<number, GraphicActor> = new BiMapStore();
    private name_to_actor: Map<string, GraphicActor> = new Map();

    constructor(engine: GraphicEngine) {
        this.engine = engine;
    }

    add(actor: GraphicActor): number {
        const existing = this.name_to_actor.get(actor.name);
        if (existing && existing !== actor) {
            throw new Error(`Actor name "${actor.name}" is already in use`);
        }
        this.name_to_actor.set(actor.name, actor);
        return this.actors.add(actor);
    }

    remove(actor: GraphicActor) {
        if (this.name_to_actor.get(actor.name) === actor) {
            this.name_to_actor.delete(actor.name);
        }
        this.actors.remove_value(actor);
    }

    has(actor: GraphicActor): boolean {
        return this.actors.has_value(actor);
    }

    actor_id(actor: GraphicActor): number | undefined {
        return this.actors.r_get(actor);
    }

    get(id: number): GraphicActor | undefined {
        return this.actors.get(id);
    }

    find_by_name(name: string): GraphicActor | undefined {
        return this.name_to_actor.get(name);
    }

    run() {
        let changed = false;
        for (const actor of this.actors.values()) {
            changed = actor.run() || changed;
        }
        if (changed) {
            this.engine.request_redraw();
        }
    }
}

class Scene {
    engine: GraphicEngine;
    runner: GraphicActionRunner;
    history: UndoRedoSystem = new UndoRedoSystem();

    constructor(canvas: HTMLCanvasElement, engine_name = "webgpu") {
        this.engine = engine_factory.create(engine_name, canvas);
        this.runner = new GraphicActionRunner(this.engine);
        this.history.on_change = () => this.engine.request_redraw();
    }

    add_actor(actor: GraphicActor): number {
        const id = this.runner.add(actor);
        actor.scene = this;
        actor.engine = this.engine;
        return id;
    }

    remove_actor(actor: GraphicActor) {
        if (!this.runner.has(actor)) return;
        this.runner.remove(actor);
        actor.scene = null;
        actor.engine = null;
    }

    async load() {
        await this.engine.load();
    }

    update = () => {
        this.runner.run();
        this.engine.render();
        requestAnimationFrame(this.update);
    }

    // Entry point for UI: the action runs on the actor's next run()
    submit(actor: GraphicActor | string, action: GraphicAction) {
        const target = typeof actor === "string" ? this.runner.find_by_name(actor) : actor;
        if (!target || !this.runner.has(target)) {
            throw new Error(`Actor "${typeof actor === "string" ? actor : actor.name}" is not registered`);
        }
        target.queueExecutor(action);
    }

    _add_default_graphic_actor() {
        this.add_actor(new MouseHandler());
    }
}

class MouseHandler extends GraphicActor {
    constructor() {
        super("MouseHandler");
    }

    highlightObject(object: GraphicObject) {
        // Logic to highlight the object
    }
}

export { Scene, GraphicActor, GraphicActionRunner, UndoRedoSystem };
// Re-exported so callers can keep importing from base
export { Camera, GraphicEngine, GraphicObject, GraphicProgram, MeshObject, engine_factory };
export type { GraphicAction, GraphicData, GlobalContext };
