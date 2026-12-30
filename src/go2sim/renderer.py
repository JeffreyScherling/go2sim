import numpy as np

from panda3d.core import (
    CardMaker,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LMatrix4f,
    Shader,
    TransparencyAttrib,
)


# ------------------------------------------------------------
# Farben: Graphit mit dezent pinken Leuchtlinien in einem hellen Raum
# ------------------------------------------------------------

BACKGROUND_COLOR = (0.342, 0.356, 0.387)
FLOOR_COLOR = (0.212, 0.221, 0.243)
GLOW_COLOR = (0.90, 0.44, 0.66)
NEON_WHITE = (0.72, 0.80, 0.90)
TEXT_COLOR = (0.94, 0.95, 0.97, 1.0)

SHELL_COLOR = (0.46, 0.47, 0.50)
JOINT_COLOR = (0.20, 0.21, 0.23)
BLACK_COLOR = (0.03, 0.03, 0.035)

# Leuchtlinien je Koerperteil, siehe ROBOT_SHADER
GLOW_PARTS = {"trunk": 1, "hip": 2, "thigh": 3, "calf": 4}


# ------------------------------------------------------------
# Roboter-Shader: Metall mit leuchtenden Linien
# ------------------------------------------------------------

ROBOT_SHADER = Shader.make(
    Shader.SL_GLSL,

    vertex="""
    #version 130

    uniform mat4 p3d_ModelViewProjectionMatrix;
    uniform mat4 p3d_ModelMatrix;

    in vec4 p3d_Vertex;
    in vec3 p3d_Normal;

    out vec3 localPosition;
    out vec3 worldPosition;
    out vec3 worldNormal;

    void main() {
        localPosition = p3d_Vertex.xyz;
        worldPosition = (p3d_ModelMatrix * p3d_Vertex).xyz;
        worldNormal = mat3(p3d_ModelMatrix) * p3d_Normal;
        gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    }
    """,

    fragment="""
    #version 130

    uniform mat4 p3d_ViewMatrixInverse;
    uniform vec3 baseColor;
    uniform vec3 glowColor;
    uniform int part;

    in vec3 localPosition;
    in vec3 worldPosition;
    in vec3 worldNormal;

    out vec4 fragColor;

    // Linie der halben Breite w mit weichem Lichtschein
    float line(float d, float w) {
        d = abs(d);
        return (1.0 - smoothstep(w * 0.7, w, d))
            + 0.12 * exp(-d / (3.0 * w));
    }

    // 1 zwischen a und b, sonst 0
    float range(float v, float a, float b) {
        return step(a, v) * step(v, b);
    }

    float glow(vec3 p) {
        float g = 0.0;

        // Lokale Achsen: x laengs, y hoch, z seitlich
        if (part == 1) {
            // Rumpf: Laengslinien an den Seiten, Ringe vorn und hinten
            g += step(0.05, abs(p.z)) * range(p.x, -0.060, 0.095)
                * (line(p.y - 0.006, 0.0014) + line(p.y + 0.043, 0.0014));
            g += line(p.x + 0.080, 0.0014) + line(p.x - 0.115, 0.0014);

            // Kopf: Linie an den Seiten, Leuchtbalken vorn
            g += step(0.02, abs(p.z)) * range(p.x, 0.190, 0.315)
                * line(p.y - 0.052, 0.0014);
            g += step(0.300, p.x) * step(abs(p.z), 0.022)
                * line(p.y + 0.026, 0.0018);
        } else if (part == 2) {
            // Huefte: Ringe an den Raendern des Gelenks
            g += step(0.036, length(p.xy)) * line(abs(p.z) - 0.025, 0.0014);
        } else if (part == 3) {
            // Oberschenkel: Ring um das Gelenk, Linie zum Knie
            float outside = step(0.006, abs(p.z));
            g += outside * line(length(p.xy) - 0.036, 0.0014);
            g += outside * range(p.y, -0.200, -0.050)
                * line(p.x + 0.016, 0.0014);
        } else if (part == 4) {
            // Unterschenkel: Linie entlang des Beins, Ring an der Pfote
            float bend = 0.020 - 1.8 * (p.y + 0.135) * (p.y + 0.135);
            g += range(p.y, -0.180, -0.025) * line(p.x - bend, 0.0013);
            g += line(p.y + 0.205, 0.0014);
        }

        return g;
    }

    void main() {
        vec3 view = normalize(p3d_ViewMatrixInverse[3].xyz - worldPosition);
        vec3 normal = normalize(worldNormal);

        if (dot(normal, view) < 0.0) {
            normal = -normal;
        }

        vec3 keyLight = normalize(vec3(0.4, -0.6, 0.8));
        vec3 fillLight = normalize(vec3(-0.6, 0.7, 0.3));

        float diffuse = 0.55
            + 0.85 * max(dot(normal, keyLight), 0.0)
            + 0.40 * max(dot(normal, fillLight), 0.0);
        float shine = pow(
            max(dot(normal, normalize(keyLight + view)), 0.0),
            40.0
        );
        float rim = pow(1.0 - max(dot(normal, view), 0.0), 3.0);

        vec3 color = baseColor * diffuse
            + vec3(0.30, 0.32, 0.36) * shine
            + vec3(0.10, 0.12, 0.15) * rim;

        float g = glow(localPosition);
        color = mix(color, glowColor, clamp(g, 0.0, 1.0));

        fragColor = vec4(color, 1.0);
    }
    """,
)


# ------------------------------------------------------------
# Boden-Shader: dunkle Fliesen mit leuchtenden Fugen
# ------------------------------------------------------------

FLOOR_SHADER = Shader.make(
    Shader.SL_GLSL,

    vertex="""
    #version 130

    uniform mat4 p3d_ModelViewProjectionMatrix;
    uniform mat4 p3d_ModelMatrix;

    in vec4 p3d_Vertex;

    out vec3 worldPosition;

    void main() {
        worldPosition = (p3d_ModelMatrix * p3d_Vertex).xyz;
        gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    }
    """,

    fragment="""
    #version 130

    uniform mat4 p3d_ViewMatrixInverse;
    uniform vec3 backgroundColor;
    uniform vec3 floorColor;
    uniform vec3 lineColor;
    uniform vec3 glowColor;

    in vec3 worldPosition;

    out vec4 fragColor;

    // Fugen im Abstand size, unabhaengig von der Entfernung glatt
    float grid(vec2 p, float size, float width) {
        vec2 d = abs(fract(p / size - 0.5) - 0.5) * size;
        vec2 aa = fwidth(p);
        vec2 l = (1.0 - smoothstep(vec2(width), vec2(width) + 1.5 * aa, d))
            * clamp(2.0 * width / aa, 0.0, 1.0);
        return max(l.x, l.y);
    }

    float halo(vec2 p, float size) {
        vec2 d = abs(fract(p / size - 0.5) - 0.5) * size;
        return exp(-min(d.x, d.y) / 0.035);
    }

    void main() {
        vec2 p = worldPosition.xy;
        float dist = length(p3d_ViewMatrixInverse[3].xyz - worldPosition);

        float white = grid(p, 0.5, 0.0015);
        float glowing = 0.55 * grid(p, 2.0, 0.0018);

        vec3 color = floorColor
            + 0.16 * white * lineColor
            + 0.025 * halo(p, 2.0) * glowColor;
        color = mix(color, glowColor, glowing);

        float fade = exp(-dist * 0.10);
        color = mix(backgroundColor, color, fade);

        // Durchscheinend: darunter liegt das Spiegelbild des Hundes.
        fragColor = vec4(color, max(0.72, glowing));
    }
    """,
)


# ------------------------------------------------------------
# Panda3D Mesh erzeugen
# ------------------------------------------------------------

def base_color(mesh):
    """Farbe nach der Helligkeit des Materials im Robotermodell."""
    material = getattr(mesh.visual, "material", None)

    if material is None:
        return BLACK_COLOR

    brightness = float(np.mean(material.main_color[:3]))

    if brightness > 200:
        return SHELL_COLOR
    if brightness > 100:
        return JOINT_COLOR

    return BLACK_COLOR


def create_panda_mesh(mesh, parent, body_name):
    vertex_data = GeomVertexData(
        "Go2Mesh",
        GeomVertexFormat.getV3n3(),
        Geom.UHStatic,
    )

    vertex_writer = GeomVertexWriter(
        vertex_data,
        "vertex",
    )

    normal_writer = GeomVertexWriter(
        vertex_data,
        "normal",
    )

    for vertex, normal in zip(mesh.vertices, mesh.vertex_normals):
        vertex_writer.addData3f(
            float(vertex[0]),
            float(vertex[1]),
            float(vertex[2]),
        )

        normal_writer.addData3f(
            float(normal[0]),
            float(normal[1]),
            float(normal[2]),
        )

    triangles = GeomTriangles(Geom.UHStatic)

    for face in mesh.faces:
        triangles.addVertices(
            int(face[0]),
            int(face[1]),
            int(face[2]),
        )

    triangles.closePrimitive()

    geometry = Geom(vertex_data)
    geometry.addPrimitive(triangles)

    node = GeomNode("Go2Link")
    node.addGeom(geometry)

    model = parent.attachNewNode(node)

    model.setTwoSided(True)
    model.setShader(ROBOT_SHADER)
    model.setShaderInput("baseColor", base_color(mesh))
    model.setShaderInput("glowColor", GLOW_COLOR)
    model.setShaderInput(
        "part",
        GLOW_PARTS.get(body_name.split("_")[-1], 0),
    )

    return model


# ------------------------------------------------------------
# Boden mit Spiegelbild
# ------------------------------------------------------------

def create_floor(parent, robot_root, height):
    maker = CardMaker("floor")
    maker.setFrame(-50, 50, -50, 50)

    floor = parent.attachNewNode(maker.generate())
    floor.setP(90)
    floor.setZ(height)
    floor.setTwoSided(True)
    floor.setTransparency(TransparencyAttrib.MAlpha)
    floor.setShader(FLOOR_SHADER)
    floor.setShaderInput("backgroundColor", BACKGROUND_COLOR)
    floor.setShaderInput("floorColor", FLOOR_COLOR)
    floor.setShaderInput("lineColor", NEON_WHITE)
    floor.setShaderInput("glowColor", GLOW_COLOR)

    # Derselbe Hund noch einmal, am Boden gespiegelt
    mirror = parent.attachNewNode("mirror")
    mirror.setZ(2.0 * height)
    mirror.setSz(-1.0)
    robot_root.instanceTo(mirror)

    return floor


# ------------------------------------------------------------
# MuJoCo-Transformation nach Panda3D
# ------------------------------------------------------------

def to_panda_matrix(matrix):
    return LMatrix4f(
        *matrix.T.flatten().tolist()
    )


def mujoco_body_matrix(data, body_id):
    matrix = np.eye(4)

    matrix[:3, :3] = data.xmat[
        body_id
    ].reshape(3, 3)

    matrix[:3, 3] = data.xpos[body_id]

    return matrix


# ------------------------------------------------------------
# Rendering-Mixin
# ------------------------------------------------------------

class RendererMixin:

    def update_rendering(self):
        for frame, node in self.mesh_nodes.items():
            body_id = self.mesh_body_ids[frame]

            body_transform = mujoco_body_matrix(
                self.data,
                body_id,
            )

            mesh_transform = (
                body_transform
                @ self.mesh_offsets[frame]
            )

            node.setMat(
                to_panda_matrix(mesh_transform)
            )
