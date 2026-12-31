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
    PTA_LVecBase4f,
    LVecBase4f,
    OmniBoundingVolume,
    Shader,
    TransparencyAttrib,
)


# ------------------------------------------------------------
# Farben: Boden und Fell des Hundes sind waehlbar
# ------------------------------------------------------------

# Boden: "outback" oder "dschungle"
FLOOR = "outback"

# Je Boden: Hintergrund, Boden, Pflanzen (Gras oder Adern), Steine oder
# Blueten, Dauer der Pfotenabdruecke in s
FLOORS = {
    "outback": (
        (0.66, 0.43, 0.31), (0.56, 0.22, 0.09),
        (0.52, 0.44, 0.23), (0.62, 0.37, 0.25), 4.0,
    ),
    "dschungle": (
        (0.075, 0.135, 0.19), (0.045, 0.105, 0.12),
        (0.62, 0.36, 0.95), (0.10, 0.78, 0.85), 2.5,
    ),
}
(
    BACKGROUND_COLOR,
    FLOOR_COLOR,
    PLANT_COLOR,
    BLOSSOM_COLOR,
    PAW_PRINT_DURATION,
) = FLOORS[FLOOR]

SHADOW_COLOR = (0.10, 0.035, 0.02)
# Verschiebung je Meter Hoehe, passend zum Licht im ROBOT_SHADER
SHADOW_SLOPE = (0.4 / 0.8, -0.6 / 0.8)

# Stehende Grasbueschel im Outback: Anzahl je Quadratmeter, Hoehe in m
GRASS_DENSITY = 0.6
GRASS_HEIGHT = (0.12, 0.30)
TEXT_COLOR = (0.94, 0.95, 0.97, 1.0)

BLACK_COLOR = (0.03, 0.03, 0.035)

# Fell des Hundes: "dingo" oder "avatar"
COAT = "dingo"

# Je Fell: helle und mittlere Teile des Modells, Leuchtlinien und Titel
COATS = {
    "dingo": ((0.60, 0.41, 0.24), (0.55, 0.37, 0.21), (0.93, 0.66, 0.36)),
    "avatar": ((0.13, 0.44, 0.66), (0.07, 0.34, 0.40), (0.25, 0.95, 0.68)),
}
SHELL_COLOR, JOINT_COLOR, GLOW_COLOR = COATS[COAT]

# Leuchtlinien je Koerperteil, siehe ROBOT_SHADER
GLOW_PARTS = {"trunk": 1, "hip": 2, "thigh": 3, "calf": 4}

# Anzahl der Pfotenabdruecke, auch in FLOOR_COMMON
PAW_PRINT_COUNT = 24


# ------------------------------------------------------------
# Roboter-Shader: Dingofell oder gestreifte Haut mit Leuchtlinien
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
    uniform bool dingo;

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

    float hash(vec3 p) {
        p = fract(p * 0.1031);
        p += dot(p, p.zyx + 31.32);
        return fract((p.x + p.y) * p.z);
    }

    float noise(vec3 p) {
        vec3 i = floor(p);
        vec3 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        vec2 e = vec2(0.0, 1.0);
        return mix(
            mix(mix(hash(i), hash(i + e.yxx), f.x),
                mix(hash(i + e.xyx), hash(i + e.yyx), f.x), f.y),
            mix(mix(hash(i + e.xxy), hash(i + e.yxy), f.x),
                mix(hash(i + e.xyy), hash(i + e.yyy), f.x), f.y),
            f.z
        );
    }

    // Dunkle, unregelmaessige Querstreifen, am Bein entlang y
    float stripes(vec3 p) {
        float along = part >= 3 ? p.y : p.x;
        float v = sin(along * 150.0 + 5.0 * noise(p * 28.0));
        return smoothstep(0.35, 1.05, v + 0.9 * noise(p * 45.0 + 9.0) - 0.45);
    }

    // Kleine Leuchtpunkte auf der Haut
    float dots(vec3 p) {
        vec3 cell = floor(p / 0.017);
        float h = hash(cell + 50.0);
        vec3 center = (cell + 0.3 + 0.4 * vec3(h, fract(h * 7.0), fract(h * 13.0)))
            * 0.017;
        return step(0.72, h)
            * (1.0 - smoothstep(0.0016, 0.0026, length(p - center)));
    }

    // Sandfarbenes Fell, dunkler Ruecken, helle Unterseite und Pfoten
    vec3 dingoFur(vec3 p, vec3 fur) {
        vec3 cream = vec3(0.84, 0.74, 0.58);
        float n = noise(p * 40.0) - 0.5;
        float light = 0.0;

        // Kurze Haare: feines, in die Laenge gezogenes Rauschen
        vec3 hair = part >= 3 ? p * vec3(1100.0, 450.0, 1100.0)
            : p * vec3(450.0, 1100.0, 1100.0);
        fur *= (0.90 + 0.20 * noise(hair)) * (0.90 + 0.20 * noise(p * 22.0));

        if (part == 1) {
            fur *= 1.0 - 0.35 * smoothstep(0.03, 0.09, p.y + 0.02 * n);
            // Bauch und Schnauze
            light = 1.0 - smoothstep(-0.055, -0.025, p.y + 0.03 * n);
            light = max(light, smoothstep(0.285, 0.305, p.x + 0.02 * n)
                * (1.0 - smoothstep(0.02, 0.05, p.y)));
        } else if (part == 4) {
            // Helle Socken
            light = 1.0 - smoothstep(-0.150, -0.105, p.y + 0.05 * n);
        }

        return mix(fur, cream * (0.92 + 0.16 * noise(hair)), light);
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

        // Schwarze Teile haben kein Muster
        float skin = step(0.10, max(baseColor.r, baseColor.b));
        vec3 surface = baseColor * (1.0 - 0.38 * skin * stripes(localPosition));

        if (dingo) {
            surface = mix(baseColor, dingoFur(localPosition, baseColor), skin);
            // Fell glaenzt kaum
            shine *= 0.15;
        }

        vec3 color = surface * diffuse
            + vec3(0.30, 0.32, 0.36) * shine
            + vec3(0.10, 0.12, 0.15) * rim;

        float g = dingo ? 0.0
            : glow(localPosition) + 0.85 * skin * dots(localPosition);
        color = mix(color, glowColor, clamp(g, 0.0, 1.0));

        fragColor = vec4(color, 1.0);
    }
    """,
)


# ------------------------------------------------------------
# Boden-Shader: gemeinsamer Teil
# ------------------------------------------------------------

FLOOR_VERTEX = """
    #version 130

    uniform mat4 p3d_ModelViewProjectionMatrix;
    uniform mat4 p3d_ModelMatrix;

    in vec4 p3d_Vertex;

    out vec3 worldPosition;

    void main() {
        worldPosition = (p3d_ModelMatrix * p3d_Vertex).xyz;
        gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    }
"""

FLOOR_COMMON = """
    #version 130

    uniform mat4 p3d_ViewMatrixInverse;
    uniform float osg_FrameTime;
    uniform vec3 backgroundColor;
    uniform vec3 floorColor;
    uniform vec3 plantColor;
    uniform vec3 blossomColor;

    // Pfotenabdruecke: x, y, Alter (0 bis 1), Staerke
    uniform vec4 pawPrints[24];

    in vec3 worldPosition;

    out vec4 fragColor;

    vec2 hash(vec2 p) {
        vec3 q = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
        q += dot(q, q.yzx + 33.33);
        return fract((q.xx + q.yz) * q.zy);
    }

    float noise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
            mix(hash(i).x, hash(i + vec2(1.0, 0.0)).x, f.x),
            mix(hash(i + vec2(0.0, 1.0)).x, hash(i + vec2(1.0, 1.0)).x, f.x),
            f.y
        );
    }

    float moss(vec2 p) {
        return 0.5 * noise(p) + 0.3 * noise(p * 2.3 + 7.0)
            + 0.2 * noise(p * 5.1 + 19.0);
    }

"""


# ------------------------------------------------------------
# Dschungel: Waldboden mit leuchtenden Adern, Blueten und Abdruecken
# ------------------------------------------------------------

JUNGLE_SHADER = Shader.make(
    Shader.SL_GLSL,
    vertex=FLOOR_VERTEX,
    fragment=FLOOR_COMMON + """
    // Adern: Linien, an denen das Rauschen den Wert 0.5 hat
    float veins(vec2 p, float width) {
        float d = abs(noise(p) + 0.25 * noise(p * 2.7) - 0.62);
        float aa = fwidth(d) + 0.0001;
        float line = (1.0 - smoothstep(width, width + 1.5 * aa, d))
            * clamp(2.0 * width / aa, 0.0, 1.0);
        return line + 0.22 * exp(-d / (4.0 * width));
    }

    // Leuchtende Blueten: je Feld ein Punkt an zufaelliger Stelle
    vec2 blossoms(vec2 p, float size) {
        vec2 cell = floor(p / size);
        vec2 h = hash(cell);
        vec2 center = (cell + 0.2 + 0.6 * h) * size;
        float d = length(p - center);
        float radius = size * (0.02 + 0.04 * h.y);
        float pulse = 0.7 + 0.3 * sin(osg_FrameTime * (0.6 + h.x) + 40.0 * h.y);
        float light = 1.0 - smoothstep(radius, radius + fwidth(d) + 0.002, d);
        light += 0.35 * exp(-d / (2.0 * radius));
        // Am Rand des Feldes auslaufen, sonst waeren Kanten sichtbar
        light *= 1.0 - smoothstep(0.12 * size, 0.20 * size, d);
        return vec2(light * pulse * step(0.45, h.x), h.y);
    }

    void main() {
        vec2 p = worldPosition.xy;
        float dist = length(p3d_ViewMatrixInverse[3].xyz - worldPosition);

        float m = moss(p * 3.0);
        float fine = noise(p * 60.0);
        vec3 color = floorColor * (0.45 + 1.0 * m + 0.35 * fine * m);

        // Lichtwellen laufen langsam durch die Adern
        float wave = 0.65 + 0.35 * sin(
            6.0 * noise(p * 0.7) + 1.5 * p.x - 0.9 * osg_FrameTime
        );
        color += plantColor * wave
            * (0.50 * veins(p * 1.1, 0.008) + 0.22 * veins(p * 3.1 + 5.0, 0.012));

        vec2 big = blossoms(p, 0.55);
        vec2 small = blossoms(p + 3.7, 0.21);
        color += 0.85 * big.x * mix(plantColor, blossomColor, step(0.4, big.y));
        color += 0.60 * small.x * mix(plantColor, blossomColor, small.y);

        // Unter den Pfoten leuchtet der Boden auf, ein Ring breitet sich aus
        float steps = 0.0;
        for (int i = 0; i < 24; i++) {
            vec4 paw = pawPrints[i];
            float d = length(p - paw.xy);
            float rest = paw.w * (1.0 - paw.z) * (1.0 - paw.z);
            float ring = d - 0.04 - 0.30 * paw.z;
            // Groesster Wert statt Summe, damit Abdruecke getrennt bleiben
            steps = max(steps, rest * (
                (0.4 + 0.9 * m) * exp(-d * d / 0.0035)
                + 0.45 * m * exp(-ring * ring / 0.0004)
            ));
        }
        color += steps * plantColor;

        color = mix(backgroundColor, color, exp(-dist * 0.10));

        // Durchscheinend: darunter liegt das Spiegelbild des Hundes.
        fragColor = vec4(color, 0.85);
    }
    """,
)


# ------------------------------------------------------------
# Outback: rote Erde mit Windrippeln und Steinen, darauf Grasbueschel
# ------------------------------------------------------------

OUTBACK_SHADER = Shader.make(
    Shader.SL_GLSL,
    vertex=FLOOR_VERTEX,
    fragment=FLOOR_COMMON + """
    // Steine: je Feld hoechstens einer, x: Flaeche, y: Licht, z: Schatten
    vec3 stones(vec2 p, float size) {
        vec2 cell = floor(p / size);
        vec2 h = hash(cell);
        vec2 q = p - (cell + 0.3 + 0.4 * h) * size;
        float radius = size * (0.05 + 0.10 * h.y);
        float edge = radius * (0.75 + 0.5 * noise(q / radius * 1.3 + 90.0 * h));
        float aa = fwidth(p.x) + fwidth(p.y);
        float there = step(0.68, h.x);
        float d = length(q);
        float shade = length(q - vec2(-0.35, 0.5) * radius);
        return there * vec3(
            1.0 - smoothstep(edge - aa, edge + aa, d),
            clamp(0.5 + 0.5 * dot(q / radius, vec2(0.55, -0.83)), 0.0, 1.0),
            1.0 - smoothstep(0.7 * edge, 1.25 * edge + aa, shade)
        );
    }

    void main() {
        vec2 p = worldPosition.xy;
        float dist = length(p3d_ViewMatrixInverse[3].xyz - worldPosition);

        // Rote Erde mit helleren und dunkleren Flecken
        float patches = moss(p * 0.9);
        float detail = exp(-dist * 0.15);
        vec3 color = floorColor * (0.62 + 0.75 * patches);
        color = mix(color, vec3(0.70, 0.36, 0.17),
            0.55 * smoothstep(0.50, 0.75, moss(p * 0.6 + 31.0)));
        color *= 1.0 + detail * 0.30 * (noise(p * 130.0) - 0.5);

        // Windrippeln im Sand
        float wind = 34.0 * (p.x * 0.45 + p.y * 0.9) + 7.0 * noise(p * 1.4)
            + 2.0 * noise(p * 4.0);
        color *= 1.0 + 0.13 * detail * sin(wind)
            * smoothstep(0.35, 0.65, noise(p * 0.5 + 11.0));

        // Abdruecke: eingedrueckter Sand mit hellem Rand, den der Wind verweht
        float press = 0.0;
        float rim = 0.0;
        for (int i = 0; i < 24; i++) {
            vec4 paw = pawPrints[i];
            float d = length(p - paw.xy) + 0.008 * (noise(p * 90.0) - 0.5);
            float rest = paw.w * (1.0 - paw.z);
            press = max(press, rest * (1.0 - smoothstep(0.022, 0.034, d)));
            rim = max(rim, rest * exp(-pow((d - 0.043) / 0.008, 2.0)));
        }
        color *= (1.0 - 0.38 * press) * (1.0 + 0.16 * rim * (1.0 - press));

        vec3 small = stones(p, 0.16);
        vec3 big = stones(p + 5.3, 0.70);
        color *= 1.0 - 0.45 * max(small.z, big.z);
        color = mix(color, blossomColor * (0.55 + 0.75 * small.y), small.x);
        color = mix(color, blossomColor * (0.50 + 0.80 * big.y)
            * (0.85 + 0.3 * noise(p * 60.0)), big.x);

        color = mix(backgroundColor, color, exp(-dist * 0.055));

        // Durchscheinend: darunter liegt der Schatten des Hundes. Der
        // Anteil des Hintergrunds wird vorher abgezogen.
        float alpha = 0.55;
        fragColor = vec4((color - (1.0 - alpha) * backgroundColor) / alpha, alpha);
    }
    """,
)

GRASS_SHADER = Shader.make(
    Shader.SL_GLSL,

    vertex="""
    #version 130

    uniform mat4 p3d_ModelViewProjectionMatrix;
    uniform float osg_FrameTime;

    in vec4 p3d_Vertex;
    // Keine Normale: Hoehe im Halm (0 bis 1), Helligkeit, Phase im Wind
    in vec3 p3d_Normal;

    out vec3 worldPosition;
    out vec2 blade;

    void main() {
        vec4 position = p3d_Vertex;
        float bend = p3d_Normal.x * p3d_Normal.x;
        position.xy += vec2(0.45, 0.9) * 0.012 * bend
            * sin(1.8 * osg_FrameTime + p3d_Normal.z - 0.8 * position.x);
        worldPosition = position.xyz;
        blade = p3d_Normal.xy;
        gl_Position = p3d_ModelViewProjectionMatrix * position;
    }
    """,

    fragment="""
    #version 130

    uniform mat4 p3d_ViewMatrixInverse;
    uniform vec3 backgroundColor;
    uniform vec3 plantColor;

    in vec3 worldPosition;
    in vec2 blade;

    out vec4 fragColor;

    void main() {
        // Unten dunkel, an den Spitzen strohig hell
        vec3 color = plantColor * blade.y * (0.45 + 1.05 * blade.x);
        float dist = length(p3d_ViewMatrixInverse[3].xyz - worldPosition);
        color = mix(backgroundColor, color, exp(-dist * 0.055));
        fragColor = vec4(color, 1.0);
    }
    """,
)

SHADOW_SHADER = Shader.make(
    Shader.SL_GLSL,
    vertex=FLOOR_VERTEX,
    fragment="""
    #version 130

    uniform vec3 shadowColor;

    out vec4 fragColor;

    void main() {
        fragColor = vec4(shadowColor, 1.0);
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
    model.setShaderInput("dingo", COAT == "dingo")
    model.setShaderInput(
        "part",
        GLOW_PARTS.get(body_name.split("_")[-1], 0),
    )

    return model


# ------------------------------------------------------------
# Boden mit Spiegelbild oder Schatten
# ------------------------------------------------------------

def triangle_node(name, vertices):
    """Dreiecke aus Zeilen mit Position und drei weiteren Werten."""
    vertex_data = GeomVertexData(
        name, GeomVertexFormat.getV3n3(), Geom.UHStatic
    )
    vertex_data.uncleanSetNumRows(len(vertices))
    vertex_data.modifyArrayHandle(0).copyDataFrom(vertices.tobytes())
    triangles = GeomTriangles(Geom.UHStatic)
    triangles.addConsecutiveVertices(0, len(vertices))
    geometry = Geom(vertex_data)
    geometry.addPrimitive(triangles)
    node = GeomNode(name)
    node.addGeom(geometry)
    return node


def create_grass(parent, height, half_size=50, tile=10, blades=45):
    """Grasbueschel ohne Physik, in Kacheln, damit nur Sichtbares zaehlt."""
    random = np.random.default_rng(7)
    grass = parent.attachNewNode("grass")
    count = int(GRASS_DENSITY * tile * tile)

    for corner in np.ndindex(2 * half_size // tile, 2 * half_size // tile):
        center = (np.array(corner) + random.random((count, 2))) * tile
        center -= half_size
        # Am Start steht der Hund frei.
        center = center[np.hypot(*center.T) > 0.6]

        size = random.uniform(*GRASS_HEIGHT, (len(center), 1))
        shape = (len(center), blades)
        angle = random.uniform(0, 2 * np.pi, shape)
        lean = random.uniform(0.1, 1.0, shape)
        length = size * random.uniform(0.65, 1.0, shape)
        shade = random.uniform(0.75, 1.15, shape)
        phase = np.broadcast_to(random.uniform(0, 6.3, (len(center), 1)), shape)

        out = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
        side = np.stack([-out[..., 1], out[..., 0]], axis=-1)

        def point(part, width):
            """Punkt auf dem Halm, der sich nach aussen neigt."""
            reach = length * lean * (0.12 + 0.65 * part ** 1.5)
            xy = center[:, None] + out * reach[..., None] + side * width
            z = height + length * part * (1.0 - 0.45 * lean * part)
            part = np.full(shape, part)
            return np.stack(
                [xy[..., 0], xy[..., 1], z, part, shade, phase], axis=-1
            )

        a, b = point(0.0, -0.0025), point(0.0, 0.0025)
        c, d = point(0.55, -0.002), point(0.55, 0.002)
        tip = point(1.0, 0.0)
        vertices = np.stack([a, b, c, b, d, c, c, d, tip], axis=2)
        vertices = vertices.reshape(-1, 6).astype(np.float32)

        grass.attachNewNode(triangle_node("GrassTile", vertices))

        flat = vertices.copy()
        flat[:, :2] -= (vertices[:, 2:3] - height) * SHADOW_SLOPE
        flat[:, 2] = height - 0.003
        shadow = grass.attachNewNode(triangle_node("GrassShadow", flat))
        shadow.setShader(SHADOW_SHADER)
        shadow.setShaderInput("shadowColor", SHADOW_COLOR)

    grass.setTwoSided(True)
    grass.setShader(GRASS_SHADER)
    grass.setShaderInput("backgroundColor", BACKGROUND_COLOR)
    grass.setShaderInput("plantColor", PLANT_COLOR)


def create_shadow(parent, model, height):
    """Projiziert das Modell entlang des Lichts flach auf den Boden."""
    x, y = SHADOW_SLOPE
    shadow = parent.attachNewNode("shadow")
    # Nicht ganz flach, sonst waere die Matrix singulaer.
    shadow.setMat(LMatrix4f(
        1, 0, 0, 0,
        0, 1, 0, 0,
        -x, -y, 0.001, 0,
        x * height, y * height, 0.999 * height - 0.003, 1,
    ))
    shadow.setShader(SHADOW_SHADER, 1)
    shadow.setShaderInput("shadowColor", SHADOW_COLOR)
    model.instanceTo(shadow)
    # Mit der fast flachen Matrix haelt Panda3D den Schatten sonst
    # manchmal faelschlich fuer unsichtbar.
    shadow.node().setBounds(OmniBoundingVolume())
    shadow.node().setFinal(True)


def create_floor(parent, robot_root, height):
    maker = CardMaker("floor")
    maker.setFrame(-50, 50, -50, 50)

    floor = parent.attachNewNode(maker.generate())
    floor.setP(90)
    floor.setZ(height)
    floor.setTwoSided(True)
    floor.setTransparency(TransparencyAttrib.MAlpha)
    floor.setShader(
        OUTBACK_SHADER if FLOOR == "outback" else JUNGLE_SHADER
    )
    floor.setShaderInput("backgroundColor", BACKGROUND_COLOR)
    floor.setShaderInput("floorColor", FLOOR_COLOR)
    floor.setShaderInput("plantColor", PLANT_COLOR)
    floor.setShaderInput("blossomColor", BLOSSOM_COLOR)

    if FLOOR == "outback":
        create_shadow(parent, robot_root, height)
        create_grass(parent, height)
        return floor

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

    def update_paw_prints(self, dt):
        """Laesst den Boden dort leuchten, wo eine Pfote aufsetzt."""
        self.paw_prints[:, 2] = np.minimum(
            self.paw_prints[:, 2] + dt / PAW_PRINT_DURATION, 1.0
        )

        for leg, geom_id in self.foot_geom_ids.items():
            if self.foot_forces[leg] < 5.0:
                self.paw_print_index[leg] = None
                continue

            if self.paw_print_index[leg] is None:
                # Der aelteste Abdruck wird ueberschrieben.
                self.paw_print_index[leg] = int(
                    np.argmax(self.paw_prints[:, 2])
                )

            x, y = self.data.geom_xpos[geom_id][:2]
            self.paw_prints[self.paw_print_index[leg]] = (x, y, 0.0, 1.0)

        self.floor.setShaderInput(
            "pawPrints",
            PTA_LVecBase4f(
                [LVecBase4f(*map(float, paw)) for paw in self.paw_prints]
            ),
        )
