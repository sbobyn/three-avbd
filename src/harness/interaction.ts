// The interaction helper (../interaction/interaction3d.ts) over a backend: picking reads the
// backend's snapshot, and the shape of each body comes from the spec, for those it spawns, and
// from the helper, for those added through it. Dev-only: not part of the package.

import { Interaction3D, SNAPSHOT_LAYOUT, type Commands3D, type Interactive3D, type Pickable3D } from '../interaction/interaction3d.ts';
import { initialBodyCount, type SceneSpec3D } from '../scene/spec.ts';
import type { Backend } from './backend.ts';

/** A backend built from `spec`, as the helper sees it. Bodies must be added only through it, so it knows every body's shape. */
class BackendScene3D implements Interactive3D {
  readonly poseLayout = SNAPSHOT_LAYOUT;
  readonly commands: Commands3D;
  state: Float64Array = new Float64Array(0);
  private readonly backend: Backend;
  private readonly spec: SceneSpec3D;
  /** Shape of each body that exists, in snapshot order. */
  private readonly bodies: Pickable3D[];
  /** The spec's next spawned body. */
  private nextSpawn: number;

  constructor(backend: Backend, spec: SceneSpec3D) {
    if (backend.stateSize !== 13) throw new Error('Interaction3D: needs a 3D backend');
    const commands = backend.capabilities.commands;
    if (!commands) throw new Error('Interaction3D: the backend cannot add bodies or pulls');
    this.backend = backend;
    this.spec = spec;
    this.nextSpawn = initialBodyCount(spec);
    this.bodies = spec.bodies.slice(0, this.nextSpawn);
    this.commands = {
      ...commands,
      addBody: (body) => {
        this.sync();
        const i = commands.addBody(body);
        if (i === null) return null;
        if (i !== this.bodies.length) throw new Error(`Interaction3D: expected the added body at ${this.bodies.length}, the backend put it at ${i}`);
        this.bodies.push(body);
        return i;
      },
    };
    this.sync();
  }

  /** Catch up with the bodies the spec spawned since (the backend adds them as it steps). */
  private sync(): void {
    while (this.bodies.length < this.backend.bodyCount) {
      const body = this.spec.bodies[this.nextSpawn++];
      if (!body) throw new Error('Interaction3D: the backend has bodies it was not told of');
      this.bodies.push(body);
    }
  }

  async refresh(): Promise<void> {
    this.state = await this.backend.snapshot();
  }

  poses(): Float64Array {
    return this.state;
  }

  pickables(): readonly Pickable3D[] {
    this.sync();
    return this.bodies;
  }
}

/**
 * Pick, drag and shoot in a running 3D backend built from `spec`. Picking reads the poses of the
 * last `refresh` (a GPU backend reads its bodies back), so a viewer refreshes as often as it
 * needs fresh poses; dragging and shooting take effect at the backend's next step. Bodies must
 * be added only through this helper while it is in use, so it knows every body's shape.
 */
export class BackendInteraction3D extends Interaction3D {
  private readonly view: BackendScene3D;

  constructor(backend: Backend, spec: SceneSpec3D) {
    const view = new BackendScene3D(backend, spec);
    super(view);
    this.view = view;
  }

  /** Take the backend's current poses for picking. */
  refresh(): Promise<void> {
    return this.view.refresh();
  }

  /** Poses as of the last refresh, 13 numbers per body. */
  get state(): Float64Array {
    return this.view.state;
  }
}
