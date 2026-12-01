import type { GraphicActor } from "./base";

type Rollback = () => void;

interface UndoRedoCommand {
    name: string;
    run: () => Rollback | void;
    rollbacks: Rollback[];
}

const UR_COMMAND = Symbol("ur_command");

function isUrCommand(fn: unknown): boolean {
    return typeof fn === "function" && (fn as any)[UR_COMMAND] === true;
}

class UndoRedoSystem {
    undo_stack: UndoRedoCommand[] = [];
    redo_stack: UndoRedoCommand[] = [];
    limit = 100;
    on_change: (() => void) | null = null;

    // Rollbacks of the commands currently running; nested commands append to the top frame
    private frames: Rollback[][] = [];
    private is_undoing = false;

    get canUndo() {
        return this.undo_stack.length > 0;
    }

    get canRedo() {
        return this.redo_stack.length > 0;
    }

    execute(name: string, run: () => Rollback | void) {
        if (this.is_undoing) {
            run();
            return;
        }
        const parent = this.frames.at(-1);
        const rollbacks = this.collect(run);
        if (parent) {
            parent.push(...rollbacks);
            return;
        }
        this.undo_stack.push({ name, run, rollbacks });
        if (this.undo_stack.length > this.limit) {
            this.undo_stack.shift();
        }
        this.redo_stack = [];
        this.on_change?.();
    }

    undo(): boolean {
        this.assertIdle();
        const command = this.undo_stack.pop();
        if (!command) return false;
        this.rollback(command.rollbacks);
        this.redo_stack.push(command);
        this.on_change?.();
        return true;
    }

    redo(): boolean {
        this.assertIdle();
        const command = this.redo_stack.pop();
        if (!command) return false;
        // Re-running yields fresh rollbacks bound to the new state
        command.rollbacks = this.collect(command.run);
        this.undo_stack.push(command);
        this.on_change?.();
        return true;
    }

    clear() {
        this.undo_stack = [];
        this.redo_stack = [];
        this.on_change?.();
    }

    private collect(run: () => Rollback | void): Rollback[] {
        const frame: Rollback[] = [];
        this.frames.push(frame);
        try {
            const rollback = run();
            if (rollback) frame.push(rollback);
        } catch (error) {
            this.rollback(frame);
            throw error;
        } finally {
            this.frames.pop();
        }
        return frame;
    }

    private rollback(rollbacks: Rollback[]) {
        this.is_undoing = true;
        try {
            for (let i = rollbacks.length - 1; i >= 0; i--) {
                rollbacks[i]();
            }
        } finally {
            this.is_undoing = false;
        }
    }

    private assertIdle() {
        if (this.frames.length > 0) {
            throw new Error("Cannot undo/redo while a command is running");
        }
    }

    // The decorated method is the redo; it may return a rollback (undo)
    static urcommand(name: string) {
        return function (_target: GraphicActor, _propertyKey: string, descriptor: PropertyDescriptor) {
            const originalMethod = descriptor.value as (...args: any[]) => Rollback | void;
            const wrapper = function (this: GraphicActor, ...args: any[]) {
                const history = this.scene?.history;
                if (!history) {
                    throw new Error(`Actor "${this.name}" is not attached to a scene`);
                }
                history.execute(name, () => originalMethod.apply(this, args));
            };
            (wrapper as any)[UR_COMMAND] = true;
            descriptor.value = wrapper;
        };
    }
}

export { UndoRedoSystem, isUrCommand };
export type { Rollback, UndoRedoCommand };
