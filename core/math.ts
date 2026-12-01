enum DataType {
    FLOAT32 = "float32",
    FLOAT64 = "float64",
    INT32 = "int32",
}

type NumberArray = Float32Array<ArrayBuffer> | Float64Array<ArrayBuffer> | Int32Array<ArrayBuffer>;

function createArray(size: number, dtype: DataType): NumberArray {
    if (dtype === DataType.FLOAT64) return new Float64Array(size);
    if (dtype === DataType.INT32) return new Int32Array(size);
    return new Float32Array(size);
}

class Matrix {
    r: number;
    c: number;
    data: NumberArray;

    constructor(r: number, c: number, dtype: DataType = DataType.FLOAT32) {
        this.r = r;
        this.c = c;
        this.data = createArray(r * c, dtype);
    }

    get(row: number, col: number): number {
        return this.data[col * this.r + row];
    }

    set(row: number, col: number, value: number) {
        this.data[col * this.r + row] = value;
    }
}

class Vec3 extends Matrix {
    static readonly r: number = 3;
    static readonly c: number = 1;

    constructor(x = 0, y = 0, z = 0) {
        super(Vec3.r, Vec3.c);
        this.data[0] = x;
        this.data[1] = y;
        this.data[2] = z;
    }

    get x() { return this.data[0]; }
    set x(v: number) { this.data[0] = v; }
    get y() { return this.data[1]; }
    set y(v: number) { this.data[1] = v; }
    get z() { return this.data[2]; }
    set z(v: number) { this.data[2] = v; }

    clone() {
        return new Vec3(this.x, this.y, this.z);
    }

    add(o: Vec3) {
        return new Vec3(this.x + o.x, this.y + o.y, this.z + o.z);
    }

    sub(o: Vec3) {
        return new Vec3(this.x - o.x, this.y - o.y, this.z - o.z);
    }

    scale(s: number) {
        return new Vec3(this.x * s, this.y * s, this.z * s);
    }

    dot(o: Vec3) {
        return this.x * o.x + this.y * o.y + this.z * o.z;
    }

    cross(o: Vec3) {
        return new Vec3(
            this.y * o.z - this.z * o.y,
            this.z * o.x - this.x * o.z,
            this.x * o.y - this.y * o.x,
        );
    }

    length() {
        return Math.hypot(this.x, this.y, this.z);
    }

    normalize() {
        const len = this.length();
        return len > 0 ? this.scale(1 / len) : new Vec3();
    }
}

// Unit quaternion (x, y, z, w) for rotation
class Quat extends Matrix {
    constructor(x = 0, y = 0, z = 0, w = 1) {
        super(4, 1);
        this.data[0] = x;
        this.data[1] = y;
        this.data[2] = z;
        this.data[3] = w;
    }

    get x() { return this.data[0]; }
    get y() { return this.data[1]; }
    get z() { return this.data[2]; }
    get w() { return this.data[3]; }

    static fromAxisAngle(axis: Vec3, radians: number) {
        const a = axis.normalize();
        const s = Math.sin(radians / 2);
        return new Quat(a.x * s, a.y * s, a.z * s, Math.cos(radians / 2));
    }
}

class Mat4 extends Matrix {
    constructor() {
        super(4, 4);
    }

    static identity() {
        const m = new Mat4();
        m.data[0] = m.data[5] = m.data[10] = m.data[15] = 1;
        return m;
    }

    multiply(o: Mat4) {
        const out = new Mat4();
        for (let col = 0; col < 4; col++) {
            for (let row = 0; row < 4; row++) {
                let sum = 0;
                for (let k = 0; k < 4; k++) {
                    sum += this.data[k * 4 + row] * o.data[col * 4 + k];
                }
                out.data[col * 4 + row] = sum;
            }
        }
        return out;
    }

    // M = T * R * S
    static compose(position: Vec3, rotation: Quat, scale: Vec3) {
        const { x, y, z, w } = rotation;
        const x2 = x + x, y2 = y + y, z2 = z + z;
        const xx = x * x2, xy = x * y2, xz = x * z2;
        const yy = y * y2, yz = y * z2, zz = z * z2;
        const wx = w * x2, wy = w * y2, wz = w * z2;

        const m = new Mat4();
        const d = m.data;
        d[0] = (1 - (yy + zz)) * scale.x;
        d[1] = (xy + wz) * scale.x;
        d[2] = (xz - wy) * scale.x;
        d[4] = (xy - wz) * scale.y;
        d[5] = (1 - (xx + zz)) * scale.y;
        d[6] = (yz + wx) * scale.y;
        d[8] = (xz + wy) * scale.z;
        d[9] = (yz - wx) * scale.z;
        d[10] = (1 - (xx + yy)) * scale.z;
        d[12] = position.x;
        d[13] = position.y;
        d[14] = position.z;
        d[15] = 1;
        return m;
    }

    // Right-handed view matrix: the camera looks down its local -Z
    static lookAt(eye: Vec3, target: Vec3, up: Vec3) {
        const z = eye.sub(target).normalize();
        const x = up.cross(z).normalize();
        const y = z.cross(x);

        const m = new Mat4();
        const d = m.data;
        d[0] = x.x; d[1] = y.x; d[2] = z.x;
        d[4] = x.y; d[5] = y.y; d[6] = z.y;
        d[8] = x.z; d[9] = y.z; d[10] = z.z;
        d[12] = -x.dot(eye);
        d[13] = -y.dot(eye);
        d[14] = -z.dot(eye);
        d[15] = 1;
        return m;
    }

    // Maps view-space depth near..far to clip depth 0..1 (WebGPU convention, unlike OpenGL's -1..1)
    static perspective(fov_y: number, aspect: number, near: number, far: number) {
        const f = 1 / Math.tan(fov_y / 2);
        const nf = 1 / (near - far);

        const m = new Mat4();
        const d = m.data;
        d[0] = f / aspect;
        d[5] = f;
        d[10] = far * nf;
        d[11] = -1;
        d[14] = far * near * nf;
        return m;
    }
}

class Transform {
    position = new Vec3();
    rotation = new Quat();
    scale = new Vec3(1, 1, 1);

    toMatrix() {
        return Mat4.compose(this.position, this.rotation, this.scale);
    }
}

export { DataType, Matrix, Vec3, Quat, Mat4, Transform };
export type { NumberArray };
