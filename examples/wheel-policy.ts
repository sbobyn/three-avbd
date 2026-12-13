import type { Joint } from 'three-avbd';

export interface WheelWaypoint {
  x: number;
  z: number;
}

export interface WheelPose extends WheelWaypoint {
  /** Radians about +Y. Zero faces +X and a positive angle turns toward -Z. */
  heading: number;
}

export interface WheelPolicyOptions {
  /** Fixed tick duration in seconds. Call once per simulation step with a fresh pose. */
  dt: number;
  /** Wheel radius and distance between wheels, in metres. */
  wheelRadius: number;
  trackWidth: number;
  /** Wheel speed limit (rad/s) and waypoint acceptance radius (m). */
  maxWheelSpeed: number;
  arrivalTolerance: number;
}

/** Radians per second, with positive speeds rolling the vehicle forward on either side. */
export interface WheelSpeeds {
  left: number;
  right: number;
}

export interface WheelCommand extends WheelSpeeds {
  /** Index of the next target. The route length indicates completion. */
  waypointIndex: number;
}

/** Follow an ordered route using measured poses. The policy holds zero speed after the final waypoint. */
export function createWheelPolicy(waypoints: readonly WheelWaypoint[], options: WheelPolicyOptions) {
  const { dt, wheelRadius, trackWidth, maxWheelSpeed, arrivalTolerance } = options;
  for (const [name, value] of Object.entries({ dt, wheelRadius, trackWidth, maxWheelSpeed, arrivalTolerance })) {
    if (!Number.isFinite(value) || value <= 0) throw new RangeError(`${name} must be finite and positive`);
  }

  const route = Array.from(waypoints, ({ x, z }) => {
    if (!Number.isFinite(x) || !Number.isFinite(z)) throw new RangeError('Waypoint coordinates must be finite');
    return { x, z };
  });
  const driveGain = Math.min(1, 1 / dt);
  const turnGain = Math.min(4, 1 / dt);
  let next = 0;

  return {
    tick({ x, z, heading }: WheelPose): WheelCommand {
      if (![x, z, heading].every(Number.isFinite)) throw new RangeError('Pose coordinates and heading must be finite');
      for (let i = next; i < route.length; i++) {
        const dx = route[i].x - x;
        const dz = route[i].z - z;
        const distance = Math.hypot(dx, dz);
        if (!Number.isFinite(distance)) throw new RangeError('Waypoint distance must be finite');
        if (distance <= arrivalTolerance) continue;

        const angle = Math.atan2(-dz, dx) - heading;
        const error = Math.atan2(Math.sin(angle), Math.cos(angle));
        // Turn in place when facing away. Limit the approach and turn to at most their current errors per tick.
        const forward = distance * driveGain * Math.max(0, Math.cos(error));
        const turn = error * turnGain * (trackWidth / 2);
        const left = forward - turn;
        const right = forward + turn;
        const peak = Math.max(Math.abs(left), Math.abs(right));
        if (!Number.isFinite(peak)) throw new RangeError('Wheel speeds must be finite');
        next = i;
        if (peak === 0) return { left: 0, right: 0, waypointIndex: next };

        // Use one scale for both wheels so saturation preserves curvature.
        const speed = Math.min(maxWheelSpeed, peak / wheelRadius);
        return { left: left / peak * speed, right: right / peak * speed, waypointIndex: next };
      }
      next = route.length;
      return { left: 0, right: 0, waypointIndex: next };
    },
  };
}

/** Set velocity targets before World.step(). Use -1 wherever a positive hinge angle rolls backward. */
export function setWheelMotors(
  left: Joint,
  right: Joint,
  speeds: WheelSpeeds,
  maxTorque: number,
  directions: Readonly<{ left: 1 | -1; right: 1 | -1 }> = { left: 1, right: 1 },
): void {
  if (left === right || left.world !== right.world || left.type !== 'hinge' || right.type !== 'hinge') {
    throw new Error('Wheel motors require two distinct hinges in the same World');
  }
  if (!left.holding || !right.holding || left.suspended || right.suspended || left.world.isDestroyed) {
    throw new Error('Wheel motors require two active hinges');
  }
  if (left.world.error) throw left.world.error;
  const torque = Math.fround(maxTorque);
  if (!Number.isFinite(maxTorque) || !(torque > 0 && Number.isFinite(torque))) {
    throw new RangeError('Wheel motor maxTorque must be finite and positive in float32');
  }

  const wheels = [[left, speeds.left, directions.left], [right, speeds.right, directions.right]] as const;
  for (const [, speed, direction] of wheels) {
    if (direction !== 1 && direction !== -1) throw new RangeError('Wheel hinge directions must be +1 or -1');
    if (!Number.isFinite(speed) || !Number.isFinite(Math.fround(speed))) {
      throw new RangeError('Wheel speeds must fit in finite float32');
    }
  }
  for (const [joint, speed, direction] of wheels) {
    const target = speed === 0 ? 0 : direction * speed;
    const motor = joint.motor;
    // A velocity retarget resets the solver's held motor force.
    if (motor?.type === 'velocity' && motor.speed === target && motor.maxTorque === maxTorque) continue;
    joint.setMotor({ type: 'velocity', speed: target, maxTorque });
  }
}
