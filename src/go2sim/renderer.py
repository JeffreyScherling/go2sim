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


# Farben und Muster stehen in design/. In den Shadern steht @pfad@ fuer
# einen Wert aus der JSON-Datei, siehe Design.glsl().

TEXT_COLOR = (0.94, 0.95, 0.97, 1.0)

# Verschiebung je Meter Hoehe, passend zum Licht in ROBOT_FRAGMENT
SHADOW_SLOPE = (0.4 / 0.8, -0.6 / 0.8)

# Leuchtlinien je Koerperteil, siehe STRIPES
GLOW_PARTS = {"trunk": 1, "hip": 2, "thigh": 3, "calf": 4}

# Pfeile der Bodenkraft unter den Pfoten und ihrer Summe
FORCE_ARROW_COLOR = (0.02, 0.02, 0.02)
FORCE_ARROW_SCALE = 0.0025  # Laenge in m je N
FORCE_ARROW_RADIUS = 0.007
FORCE_ARROW_HEAD = (0.018, 0.045)  # Radius und Laenge der Spitze
FORCE_ARROW_MINIMUM = 5.0  # N, darunter kein Pfeil
FORCE_ARROW_SMOOTHING = 0.03  # s, sonst flackern die Pfeile

# Anzahl der Pfotenabdruecke, auch in den Boden-Shadern
PAW_PRINT_COUNT = 24


# ------------------------------------------------------------
# Roboter-Shader: Fell oder gestreifte Haut mit Leuchtlinien
# ------------------------------------------------------------

ROBOT_VERTEX = """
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
"""

ROBOT_FRAGMENT = """
    #version 130

    uniform mat4 p3d_ViewMatrixInverse;
    uniform vec3 baseColor;
    uniform int part;
    // 0 bei schwarzen Teilen, sie haben kein Muster
    uniform float skin;
    // -1 im Spiegelbild, damit es wie das Original beleuchtet ist, sonst 1
    uniform float flip;

    in vec3 localPosition;
    in vec3 worldPosition;
    in vec3 worldNormal;

    out vec4 fragColor;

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
"""

FUR = """
    // Rauschen v (0 bis 1) als Helligkeit rund um 1
    float contrast(float v, float amount) {
        return 1.0 + amount * (v - 0.5);
    }

    // Fell, dunkler Ruecken, helle Unterseite und Pfoten
    vec3 pattern(vec3 p, vec3 fur) {
        float n = noise(p * 40.0) - 0.5;
        float light = 0.0;

        // Kurze Haare: feines, in die Laenge gezogenes Rauschen
        vec3 hair = part >= 3 ? p * @hair.frequency@.yxy
            : p * @hair.frequency@.xyy;
        fur *= contrast(noise(hair), @hair.contrast@)
            * contrast(noise(p * @hair.patch_frequency@), @hair.patch_contrast@);

        if (part == 1) {
            fur *= 1.0 - @back.darkening@ * smoothstep(
                @back.y_from@, @back.y_to@, p.y + @back.edge_noise@ * n);
            // Bauch und Schnauze
            light = 1.0 - smoothstep(@belly.light_below_y@,
                @belly.fur_above_y@, p.y + @belly.edge_noise@ * n);
            light = max(light, smoothstep(@muzzle.fur_below_x@,
                @muzzle.light_above_x@, p.x + @muzzle.edge_noise@ * n)
                * (1.0 - smoothstep(@muzzle.light_below_y@,
                    @muzzle.fur_above_y@, p.y)));
        } else if (part == 4) {
            // Helle Socken
            light = 1.0 - smoothstep(@socks.light_below_y@,
                @socks.fur_above_y@, p.y + @socks.edge_noise@ * n);
        }

        return mix(fur, @colors.light_fur@
            * contrast(noise(hair), @hair.contrast_light_fur@), light);
    }

    vec3 addGlow(vec3 color, vec3 p) {
        return color;
    }

"""

STRIPES = """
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

    // Dunkle, unregelmaessige Querstreifen, am Bein entlang y
    float stripes(vec3 p) {
        float along = part >= 3 ? p.y : p.x;
        float v = sin(along * @stripes.wave_number@
            + @stripes.distortion@ * noise(p * @stripes.distortion_frequency@));
        return smoothstep(@stripes.edge.0@, @stripes.edge.1@,
            v + 0.9 * noise(p * 45.0 + 9.0) - 0.45);
    }

    // Kleine Leuchtpunkte auf der Haut
    float dots(vec3 p) {
        vec3 cell = floor(p / @dots.cell_size@);
        float h = hash(cell + 50.0);
        vec3 center = (cell + 0.3 + 0.4 * vec3(h, fract(h * 7.0), fract(h * 13.0)))
            * @dots.cell_size@;
        return step(1.0 - @dots.share_of_cells@, h)
            * (1.0 - smoothstep(@dots.radius.0@, @dots.radius.1@,
                length(p - center)));
    }

    // Grosse, unregelmaessige Flecken, auf jedem Koerperteil andere
    float patches(vec3 p) {
        vec3 q = p * @patches.frequency@ + 17.0 * float(part);
        float v = 0.8 * noise(q) + 0.2 * noise(q * 2.7);
        float limit = 1.0 - @patches.coverage@;
        return @patches.strength@ * smoothstep(limit - 0.015, limit + 0.015, v);
    }

    vec3 pattern(vec3 p, vec3 color) {
        color *= 1.0 - @stripes.darkening@ * stripes(p);
        return mix(color, @colors.patches@, patches(p));
    }

    vec3 addGlow(vec3 color, vec3 p) {
        float g = @lines.brightness@ * glow(p)
            + @dots.brightness@ * skin * dots(p);
        return mix(color, @colors.glow@, clamp(g, 0.0, 1.0));
    }

"""

ROBOT_MAIN = """
    void main() {
        vec3 view = normalize(p3d_ViewMatrixInverse[3].xyz - worldPosition);
        vec3 normal = normalize(worldNormal);
        view.z *= flip;
        normal.z *= flip;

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

        vec3 surface = mix(baseColor, pattern(localPosition, baseColor), skin);

        vec3 color = surface * diffuse
            + vec3(0.30, 0.32, 0.36) * shine * @shine@
            + vec3(0.10, 0.12, 0.15) * rim;

        color = addGlow(color, localPosition);

        fragColor = vec4(color, 1.0);
    }
"""

# Muster der Felle, "pattern" in design/dog/
COAT_PATTERNS = {"fur": FUR, "stripes": STRIPES}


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

FLOOR_COMMON = f"""
    #version 130
    #define PAW_PRINT_COUNT {PAW_PRINT_COUNT}
""" + """
    uniform mat4 p3d_ViewMatrixInverse;
    uniform float osg_FrameTime;

    // Pfotenabdruecke: x, y, Alter (0 bis 1), Staerke
    uniform vec4 pawPrints[PAW_PRINT_COUNT];
    uniform vec2 robotPosition;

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

JUNGLE = FLOOR_COMMON + """
    // Adern: Linien, an denen das Rauschen den Wert 0.5 hat
    float veins(vec2 p, float width) {
        float d = abs(noise(p) + 0.25 * noise(p * 2.7) - 0.62);
        float aa = fwidth(d) + 0.0001;
        float line = (1.0 - smoothstep(width, width + 1.5 * aa, d))
            * clamp(2.0 * width / aa, 0.0, 1.0);
        return line + @veins.halo@ * exp(-d / (4.0 * width));
    }

    // Leuchtende Blueten: je Feld ein Punkt an zufaelliger Stelle
    vec2 blossoms(vec2 p, float size) {
        vec2 cell = floor(p / size);
        vec2 h = hash(cell);
        vec2 center = (cell + 0.2 + 0.6 * h) * size;
        float d = length(p - center);
        float radius = size * mix(@blossoms.radius_per_cell_size.0@,
            @blossoms.radius_per_cell_size.1@, h.y);
        // Nur Felder mit h.x ueber hidden haben eine Bluete
        float hidden = 1.0 - @blossoms.share_of_cells@;
        float speed = mix(@blossoms.pulse.angular_speed.0@,
            @blossoms.pulse.angular_speed.1@, (h.x - hidden) / (1.0 - hidden));
        float pulse = @blossoms.pulse.base@ + @blossoms.pulse.amplitude@
            * sin(osg_FrameTime * speed + 40.0 * h.y);
        float light = 1.0 - smoothstep(radius, radius + fwidth(d) + 0.002, d);
        light += 0.35 * exp(-d / (2.0 * radius));
        // Am Rand des Feldes auslaufen, sonst waeren Kanten sichtbar
        light *= 1.0 - smoothstep(0.12 * size, 0.20 * size, d);
        return vec2(light * pulse * step(hidden, h.x), h.y);
    }

    void main() {
        vec2 p = worldPosition.xy;
        float dist = length(p3d_ViewMatrixInverse[3].xyz - worldPosition);

        float m = moss(p * @moss.frequency@);
        float fine = noise(p * @moss.fine_frequency@);
        vec3 color = @colors.floor@ * (@moss.base@ + @moss.contrast@ * m
            + @moss.fine_contrast@ * fine * m);

        // Lichtwellen laufen langsam durch die Adern
        float wave = @veins.light_wave.base@ + @veins.light_wave.amplitude@ * sin(
            @veins.light_wave.distortion@
                * noise(p * @veins.light_wave.distortion_frequency@)
            + @veins.light_wave.wave_number_x@ * p.x
            - @veins.light_wave.speed@ * osg_FrameTime
        );
        color += @colors.veins_and_paw_prints@ * wave * (
            @veins.large.brightness@
                * veins(p * @veins.large.frequency@, @veins.large.width@)
            + @veins.small.brightness@
                * veins(p * @veins.small.frequency@ + 5.0, @veins.small.width@)
        );

        vec2 big = blossoms(p, @blossoms.large.cell_size@);
        vec2 small = blossoms(p + 3.7, @blossoms.small.cell_size@);
        color += @blossoms.large.brightness@ * big.x
            * mix(@colors.veins_and_paw_prints@, @colors.blossoms@,
                step(1.0 - @blossoms.large.share_in_blossom_color@, big.y));
        color += @blossoms.small.brightness@ * small.x
            * mix(@colors.veins_and_paw_prints@, @colors.blossoms@, small.y);

        // Unter den Pfoten leuchtet der Boden auf, ein Ring breitet sich aus
        float steps = 0.0;
        for (int i = 0; i < PAW_PRINT_COUNT; i++) {
            vec4 paw = pawPrints[i];
            float d = length(p - paw.xy);
            float rest = paw.w * (1.0 - paw.z) * (1.0 - paw.z);
            float ring = d - mix(@paw_prints.ring.start_radius@,
                @paw_prints.ring.end_radius@, paw.z);
            // Groesster Wert statt Summe, damit Abdruecke getrennt bleiben
            steps = max(steps, rest * (
                (@paw_prints.spot.base@ + @paw_prints.spot.moss_share@ * m)
                    * exp(-d * d / @paw_prints.spot.falloff_m2@)
                + @paw_prints.ring.brightness@ * m
                    * exp(-ring * ring / @paw_prints.ring.falloff_m2@)
            ));
        }
        color += steps * @colors.veins_and_paw_prints@;

        color = mix(@colors.background@, color,
            exp(-dist * @fade_to_background_per_meter@));

        // Durchscheinend: darunter liegt das Spiegelbild des Hundes.
        fragColor = vec4(color, @opacity@);
    }
"""


# ------------------------------------------------------------
# Outback: rote Erde mit Windrippeln und Steinen, darauf Grasbueschel
# ------------------------------------------------------------

OUTBACK = FLOOR_COMMON + """
    // Steine: je Feld hoechstens einer, x: Flaeche, y: Licht, z: Schatten
    vec3 stones(vec2 p, float size) {
        vec2 cell = floor(p / size);
        vec2 h = hash(cell);
        vec2 q = p - (cell + 0.3 + 0.4 * h) * size;
        float radius = size * mix(@stones.radius_per_cell_size.0@,
            @stones.radius_per_cell_size.1@, h.y);
        float edge = radius * (0.75 + 0.5 * noise(q / radius * 1.3 + 90.0 * h));
        float aa = fwidth(p.x) + fwidth(p.y);
        float there = step(1.0 - @stones.share_of_cells@, h.x);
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
        float patches = moss(p * @earth.patch_frequency@);
        float detail = exp(-dist * @earth.detail_fade_per_meter@);
        vec3 color = @colors.earth@
            * (@earth.base@ + @earth.patch_contrast@ * patches);
        color = mix(color, @colors.light_sand@, @earth.light_sand.strength@
            * smoothstep(@earth.light_sand.noise_from@, @earth.light_sand.noise_to@,
                moss(p * @earth.light_sand.frequency@ + 31.0)));
        color *= 1.0 + detail * @earth.grain.contrast@
            * (noise(p * @earth.grain.frequency@) - 0.5);

        // Windrippeln im Sand
        float wind = @wind_ripples.wave_number@ * dot(p, @wind_ripples.direction@)
            + @wind_ripples.distortion@
                * noise(p * @wind_ripples.distortion_frequency@)
            + 2.0 * noise(p * 4.0);
        color *= 1.0 + @wind_ripples.contrast@ * detail * sin(wind)
            * smoothstep(@wind_ripples.area_noise_from@, @wind_ripples.area_noise_to@,
                noise(p * @wind_ripples.area_frequency@ + 11.0));

        // Abdruecke: eingedrueckter Sand mit hellem Rand, den der Wind verweht
        float press = 0.0;
        float rim = 0.0;
        for (int i = 0; i < PAW_PRINT_COUNT; i++) {
            vec4 paw = pawPrints[i];
            float d = length(p - paw.xy) + 0.008 * (noise(p * 90.0) - 0.5);
            float rest = paw.w * (1.0 - paw.z);
            press = max(press, rest * (1.0 - smoothstep(
                @paw_prints.inner_radius@, @paw_prints.outer_radius@, d)));
            rim = max(rim, rest * exp(-pow((d - @paw_prints.rim.radius@)
                / @paw_prints.rim.width@, 2.0)));
        }
        color *= (1.0 - @paw_prints.darkening@ * press)
            * (1.0 + @paw_prints.rim.brightness@ * rim * (1.0 - press));

        vec3 small = stones(p, @stones.small.cell_size@);
        vec3 big = stones(p + 5.3, @stones.large.cell_size@);
        color *= 1.0 - @stones.shadow@ * max(small.z, big.z);
        color = mix(color, @colors.stones@ * mix(@stones.small.brightness.0@,
            @stones.small.brightness.1@, small.y), small.x);
        color = mix(color, @colors.stones@ * mix(@stones.large.brightness.0@,
            @stones.large.brightness.1@, big.y)
            * (0.85 + 0.3 * noise(p * 60.0)), big.x);

        color = mix(@colors.background@, color,
            exp(-dist * @fade_to_background_per_meter@));

        // Durchscheinend: darunter liegt der Schatten des Hundes. Der
        // Anteil des Hintergrunds wird vorher abgezogen.
        float alpha = @opacity@;
        fragColor = vec4((color - (1.0 - alpha) * @colors.background@) / alpha,
            alpha);
    }
"""


# ------------------------------------------------------------
# Spiegel: glatter Boden, auf Wunsch mit leuchtenden Fugen
# ------------------------------------------------------------

MIRROR = FLOOR_COMMON + """
    // Leuchtende Fugen zwischen den Fliesen, aus der Ferne geglaettet
    float tiles(vec2 p) {
        float width = @tiles.line_width@ / 2.0;
        vec2 d = abs(fract(p / @tiles.size@ - 0.5) - 0.5) * @tiles.size@;
        vec2 aa = fwidth(p);
        vec2 line = (1.0 - smoothstep(vec2(width), vec2(width) + 1.5 * aa, d))
            * clamp(2.0 * width / aa, 0.0, 1.0);
        float halo = @tiles.halo@ * exp(-min(d.x, d.y) / @tiles.halo_width@);
        return @tiles.brightness@ * max(max(line.x, line.y), halo);
    }

    void main() {
        vec2 p = worldPosition.xy;
        float dist = length(p3d_ViewMatrixInverse[3].xyz - worldPosition);

        // Das Glas ist vorn getoent. In der Ferne wird es durchsichtig, so
        // geht der Boden ohne Kante in den Himmel dahinter ueber.
        float fade = exp(-dist * @fade_to_background_per_meter@);
        float solid = max(fade, 1.0 - smoothstep(4.0, 30.0, dist));
        vec3 color = mix(@colors.background@, @colors.glass@, fade / solid);
        float alpha = @opacity@ * solid;

        // Licht verblasst mit der Entfernung langsamer als das Glas
        float line = tiles(p) * pow(fade, 0.25)
            * (1.0 - smoothstep(12.0, 45.0, dist));
        color = mix(color, @colors.tiles@, line);
        alpha = mix(alpha, 1.0, line);

        // Rund um den Hund endet der sichtbare Boden in der Farbe des
        // Horizonts, ganz flach gesehen scheint dort der Himmel durch.
        float ending = smoothstep(@horizon.start@, @horizon.end@,
            length(p - robotPosition));
        float up = abs(p3d_ViewMatrixInverse[3].z - worldPosition.z) / dist;
        color = mix(color, @colors.background@, ending);
        // Vor dem Rand der Bodenplatte (50 m) ist er ganz durchsichtig.
        float hidden = smoothstep(0.0, 0.04, up)
            * (1.0 - smoothstep(8.0, 40.0, dist))
            * (1.0 - @horizon.reflection@);
        alpha = mix(alpha, hidden, ending);

        // Unter den Pfoten breitet sich ein Lichtring aus
        float steps = 0.0;
        for (int i = 0; i < PAW_PRINT_COUNT; i++) {
            vec4 paw = pawPrints[i];
            float rest = paw.w * (1.0 - paw.z) * (1.0 - paw.z);
            float ring = (length(p - paw.xy) - mix(@paw_prints.ring.start_radius@,
                @paw_prints.ring.end_radius@, paw.z)) / @paw_prints.ring.width@;
            steps = max(steps, rest * exp(-ring * ring));
        }
        steps *= @paw_prints.ring.brightness@;

        // Durchsichtig: darunter liegt das Spiegelbild des Hundes.
        fragColor = vec4(mix(color, @colors.paw_prints@, steps),
            mix(alpha, 1.0, steps));
    }
"""

GRASS_VERTEX = """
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
        position.xy += @wind_ripples.direction@ * @grass.wind_sway@ * bend
            * sin(1.8 * osg_FrameTime + p3d_Normal.z - 0.8 * position.x);
        worldPosition = position.xyz;
        blade = p3d_Normal.xy;
        gl_Position = p3d_ModelViewProjectionMatrix * position;
    }
"""

GRASS_FRAGMENT = """
    #version 130

    uniform mat4 p3d_ViewMatrixInverse;

    in vec3 worldPosition;
    in vec2 blade;

    out vec4 fragColor;

    void main() {
        // Unten dunkel, an den Spitzen strohig hell
        vec3 color = @colors.grass@ * blade.y * (0.45 + 1.05 * blade.x);
        float dist = length(p3d_ViewMatrixInverse[3].xyz - worldPosition);
        color = mix(@colors.background@, color,
            exp(-dist * @fade_to_background_per_meter@));
        fragColor = vec4(color, 1.0);
    }
"""

SHADOW_FRAGMENT = """
    #version 130

    out vec4 fragColor;

    void main() {
        fragColor = vec4(@colors.shadow@, 1.0);
    }
"""

# Muster der Boeden, "pattern" in design/floor/
FLOOR_PATTERNS = {"outback": OUTBACK, "jungle": JUNGLE, "mirror": MIRROR}



# ------------------------------------------------------------
# Himmel: bildfuellend hinter allem, bei Nacht oder am Tag
# ------------------------------------------------------------

SKY_VERTEX = """
    #version 130

    uniform mat4 p3d_ProjectionMatrixInverse;
    uniform mat4 p3d_ViewMatrixInverse;

    in vec4 p3d_Vertex;

    out vec3 direction;

    void main() {
        // Die Karte liegt in der xz-Ebene und fuellt das ganze Bild.
        gl_Position = vec4(p3d_Vertex.xz, 1.0, 1.0);
        vec4 view = p3d_ProjectionMatrixInverse * gl_Position;
        direction = mat3(p3d_ViewMatrixInverse) * (view.xyz / view.w);
    }
"""

SKY_COMMON = """
    #version 130

    // Farbe unter dem Horizont, wenn der Boden den Himmel nicht spiegelt (w = 1)
    uniform vec4 groundColor;

    uniform float osg_FrameTime;

    in vec3 direction;

    out vec4 fragColor;

    vec3 hash(vec3 p) {
        p = fract(p * vec3(0.1031, 0.1030, 0.0973));
        p += dot(p, p.yxz + 33.33);
        return fract((p.xxy + p.yxx) * p.zyx);
    }

    float noise(vec3 p) {
        vec3 i = floor(p);
        vec3 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        vec2 e = vec2(0.0, 1.0);
        return mix(
            mix(mix(hash(i).x, hash(i + e.yxx).x, f.x),
                mix(hash(i + e.xyx).x, hash(i + e.yyx).x, f.x), f.y),
            mix(mix(hash(i + e.xxy).x, hash(i + e.yxy).x, f.x),
                mix(hash(i + e.xyy).x, hash(i + e.yyy).x, f.x), f.y),
            f.z
        );
    }

"""

NIGHT = SKY_COMMON + """
    // Dichte der Milchstrasse: ein Band um den Himmel mit dunklen Wolken
    float milkyWay(vec3 d) {
        float away = dot(d, normalize(@milky_way.axis@)) / @milky_way.width@;
        float clouds = 0.55 * noise(d * 5.0) + 0.30 * noise(d * 12.0)
            + 0.15 * noise(d * 27.0);
        return exp(-away * away) * smoothstep(0.25, 0.75, clouds);
    }

    // Eine Lage Sterne, je Feld hoechstens einer
    vec3 stars(vec3 d, float cells, float share, float pixel) {
        vec3 cell = floor(d * cells);
        vec3 h = hash(cell);
        vec3 k = hash(cell + 71.0);
        vec3 star = normalize(cell + 0.2 + 0.6 * k);
        // Nur Sterne, die in ihrem Feld liegen, sonst waeren sie abgeschnitten
        float there = step(1.0 - share, h.x)
            * float(all(equal(floor(star * cells), cell)));

        // Viele schwache und wenige helle Sterne
        float magnitude = 0.06 + 0.94 * pow(h.y, 7.0);
        float size = mix(@stars.radius.0@, @stars.radius.1@, magnitude);
        // Kleiner als ein Bildpunkt: gleich gross zeichnen, aber schwaecher
        float drawn = max(size, 0.75 * pixel);
        magnitude *= size * size / (drawn * drawn);

        float twinkle = 1.0 - @stars.twinkle@
            * (0.5 + 0.5 * sin(osg_FrameTime * (2.0 + 4.0 * h.z) + 40.0 * k.x));
        float r = length(d - star) / drawn;
        return there * magnitude * twinkle * exp(-r * r)
            * mix(@colors.stars_warm@, @colors.stars_cool@, sqrt(k.y));
    }

    void main() {
        vec3 d = normalize(direction);
        // Unter dem Horizont gespiegelt: So scheint der Himmel durch einen
        // durchsichtigen Boden als sein eigenes Spiegelbild. Sterne und
        // Milchstrasse sind dort nur so hell wie eingestellt.
        float visible = d.z < 0.0 ? @reflected_stars@ : 1.0;
        d.z = abs(d.z);
        float pixel = length(fwidth(d)) * 0.7;

        vec3 color = mix(@colors.horizon@, @colors.zenith@,
            pow(d.z, @gradient@));

        // Dunst am Horizont schluckt das Licht der Sterne
        float clear = visible * smoothstep(0.0, 0.35, d.z);
        float band = milkyWay(d);
        color += clear * band * @milky_way.brightness@ * @colors.milky_way@;

        float share = @stars.share_of_cells@ * (0.6 + 1.2 * band);
        color += clear * @stars.brightness@ * (
            stars(d, @stars.cells.0@, share, pixel)
            + 0.6 * stars(d.yzx, @stars.cells.1@, share, pixel)
            + 0.4 * stars(d.zxy, @stars.cells.2@, share, pixel)
        );

        if (direction.z < 0.0) {
            color = mix(color, groundColor.rgb, groundColor.w);
        }
        fragColor = vec4(color, 1.0);
    }
"""


# ------------------------------------------------------------
# Dschungel am Horizont: Baumkronen in drei Tiefen, davor Palmen
# ------------------------------------------------------------

# Punkte am Horizont: x Winkel rundum, y Hoehe, beide im Bogenmass.
# Farben sind vec4 mit der Deckkraft im letzten Wert.
TREELINE = """
    const float TURN = 6.2831853;

    float leaves(vec2 p, float size, float seed) {
        vec3 q = vec3(p / size, seed);
        return 0.45 * noise(q * 3.0) + 0.33 * noise(q * 8.0)
            + 0.22 * noise(q * 19.0);
    }

    // Eine Reihe Baumkronen, die sich ueberlappen
    vec4 crowns(vec2 p, float size, float seed, float pixel) {
        float count = floor(TURN / (0.62 * size));
        float cell = floor(p.x / TURN * count);
        float leaf = leaves(p, size, seed);
        float cover = 0.0;
        float shade = 0.0;
        float front = 100.0;

        for (int k = -2; k <= 2; k++) {
            float index = cell + float(k);
            vec3 h = hash(vec3(mod(index, count), seed, 3.0));
            float radius = size * mix(0.42, 0.85, h.y);
            float middle = size * mix(0.25, 1.15, h.z * h.z);
            vec2 q = vec2(p.x - (index + 0.2 + 0.6 * h.x) / count * TURN,
                p.y - middle) / radius;
            q.y *= p.y > middle ? 1.25 : 0.8;
            float d = length(q) + 0.75 * (leaf - 0.5);
            float soft = 1.2 * pixel / radius + 0.02;
            float inside = 1.0 - smoothstep(0.9 - soft, 0.9 + soft, d);
            cover = max(cover, inside);

            // Niedrige Kronen stehen vorn
            if (inside > 0.5 && middle < front) {
                front = middle;
                shade = (0.25 + 0.75 * smoothstep(-0.7, 0.9, q.y))
                    * mix(0.7, 1.15, h.x);
            }
        }

        // Unterholz bis zum Boden
        float bush = size * (0.35 + 0.5 * leaf);
        cover = max(cover, 1.0 - smoothstep(bush - pixel, bush + pixel, p.y));
        shade = max(shade, 0.18) * smoothstep(0.15, 0.75, leaf) * 1.5;
        return vec4(mix(@colors.jungle_shadow@, @colors.jungle@, shade), cover);
    }

    vec4 palms(vec2 p, float size, float seed, float pixel) {
        float count = floor(TURN / (1.1 * size));
        float cell = floor(p.x / TURN * count);
        float cover = 0.0;
        float shade = 0.4;

        for (int k = -1; k <= 1; k++) {
            float index = cell + float(k);
            vec3 h = hash(vec3(mod(index, count), seed, 7.0));
            if (h.x > @jungle.palms@) {
                continue;
            }
            float top = size * mix(0.95, 1.6, h.y);
            float foot = (index + 0.3 + 0.4 * h.z) / count * TURN;
            float lean = size * 0.5 * (h.z - 0.5);
            float part = clamp(p.y / top, 0.0, 1.0);

            float width = size * mix(0.026, 0.014, part);
            float trunk = abs(p.x - foot - lean * part * part);
            cover = max(cover, (1.0 - smoothstep(width - 0.5 * pixel,
                width + 0.5 * pixel, trunk)) * step(p.y, top));

            // Wedel: Boegen, von denen die Blaetter herabhaengen
            float reach = size * mix(0.42, 0.58, h.z);
            vec2 q = (p - vec2(foot + lean, top)) / reach;
            if (dot(q, q) > 1.5) {
                continue;
            }
            float soft = pixel / reach;
            for (int j = 0; j < 11; j++) {
                vec3 vary = hash(vec3(index + 0.5, float(j), seed));
                float angle = radians(-28.0 + 23.6 * (float(j) + 0.8 * (vary.x - 0.5)));
                vec2 way = vec2(cos(angle), sin(angle));
                float along = dot(q, way) / mix(0.75, 1.0, vary.y);
                if (along < 0.0 || along > 1.0) {
                    continue;
                }
                // Nach aussen haengt der Wedel durch
                float bend = -mix(0.35, 0.6, vary.z) * way.x * along * along;
                float off = way.x * q.y - way.y * q.x - bend;
                float slant = 70.0 * (along - 0.9 * abs(off));
                float fringe = mix(1.0, 0.5 + 0.5 * sin(slant), 0.7);
                float wide = 0.17 * pow(along, 0.4) * sqrt(1.0 - along) * fringe + 0.008;
                float frond = 1.0 - smoothstep(wide - soft, wide + soft, abs(off));
                shade = mix(shade, (off * way.x > 0.0 ? 0.75 : 0.35)
                    * mix(0.7, 1.2, vary.y), frond);
                cover = max(cover, frond);
            }
        }
        return vec4(mix(@colors.jungle_shadow@, @colors.jungle@, shade), cover);
    }

    vec3 treeline(vec3 sky, vec3 d, float glow, float pixel) {
        vec2 p = vec2(atan(d.y, d.x) + 0.5 * TURN, d.z / length(d.xy));
        float size = @jungle.height@;
        // Je weiter weg, desto mehr Dunst und Gegenlicht der Sonne
        vec3 air = mix(@colors.horizon@, @colors.sun_edge@, 0.7 * glow);

        for (int layer = 0; layer < 3; layer++) {
            float near = float(layer) / 2.0;
            float haze = @jungle.haze@ * (1.0 - 0.75 * near);
            vec2 q = p - vec2(0.0, 0.35 * size * (1.0 - near));
            vec4 trees = crowns(q, size * mix(0.36, 0.5, near),
                11.0 + 5.0 * float(layer), pixel);
            sky = mix(sky, mix(trees.rgb, air, haze), trees.a);

            if (layer > 0) {
                vec4 palm = palms(p, size * mix(0.62, 0.85, near),
                    31.0 + 5.0 * float(layer), pixel);
                sky = mix(sky, mix(palm.rgb, air, haze), palm.a);
            }
        }

        // Bodennebel verbindet die Baeume mit dem Boden
        return mix(sky, air, 0.85 * exp(-p.y / (@jungle.mist@ * size)));
    }
"""


# ------------------------------------------------------------
# Australischer Busch am Horizont: Eukalyptus, Grasbaeume, Gestruepp
# ------------------------------------------------------------

# Punkte wie in TREELINE
BUSH = """
    float segment(vec2 p, vec2 a, vec2 b) {
        vec2 along = b - a;
        float t = clamp(dot(p - a, along) / dot(along, along), 0.0, 1.0);
        return length(p - a - t * along);
    }

    // Lichte Reihe Eukalyptus mit hellen Staemmen und lockeren Kronen
    vec4 gumTrees(vec2 p, float size, float seed, float pixel) {
        float count = floor(TURN / (0.50 * size));
        float cell = floor(p.x / TURN * count);
        float leaf = leaves(p, 0.26 * size, seed);
        float fine = noise(vec3(p / size * 70.0, seed + 3.0));
        vec4 result = vec4(0.0);

        for (int k = -2; k <= 2; k++) {
            float index = cell + float(k);
            float id = mod(index, count);
            vec3 h = hash(vec3(id, seed, 3.0));
            if (h.x > @bush.density@) {
                continue;
            }
            // Der Baum ist in q genau 1 hoch
            float tall = size * mix(0.62, 1.15, h.y);
            vec2 q = vec2(p.x - (index + 0.2 + 0.6 * h.z) / count * TURN, p.y) / tall;
            if (abs(q.x) > 0.62 || q.y > 1.15) {
                continue;
            }
            float soft = pixel / tall;
            float lean = 0.28 * (h.z - 0.5);
            float bow = lean * q.y * q.y + 0.018 * sin(7.0 * q.y + 20.0 * h.x);

            float wood = (1.0 - smoothstep(-soft, soft,
                abs(q.x - bow) - mix(0.021, 0.009, q.y))) * step(q.y, 0.72);
            float side = clamp(0.5 + (q.x - bow) * 24.0, 0.0, 1.0);
            float crown = 0.0;
            float light = 0.0;

            for (int j = 0; j < 7; j++) {
                vec3 v = hash(vec3(id + 0.5, float(j), seed + 9.0));
                float turn = mod(float(j), 2.0) < 0.5 ? -1.0 : 1.0;
                float high = 0.50 + 0.070 * float(j) + 0.06 * v.y;
                vec2 end = vec2(lean * high * high + turn * mix(0.05, 0.30, v.x)
                    * (1.25 - 0.75 * smoothstep(0.6, 1.0, high)), high);
                float from = 0.28 + 0.055 * float(j);
                vec2 start = vec2(lean * from * from, from);
                wood = max(wood, 1.0 - smoothstep(-soft, soft,
                    segment(q, start, end) - 0.0065));

                // Lockeres Laubbuendel am Ende des Astes, mit Luecken
                vec2 e = (q - end) / vec2(mix(0.13, 0.20, v.z), mix(0.065, 0.10, v.x));
                float dense = 1.0 - dot(e, e) + 2.3 * (leaf - 0.52)
                    + 1.9 * (fine - 0.5);
                float inside = smoothstep(0.10, 0.45, dense);
                light = mix(light, 0.48 + 0.34 * e.y + 0.9 * (fine - 0.35), inside);
                crown = max(crown, inside);
            }

            vec3 bark = @colors.bark@ * mix(0.55, 1.05, side);
            vec3 green = mix(@colors.bush_shadow@, @colors.gum_leaves@,
                clamp(light, 0.0, 1.0));
            // Staemme und Aeste scheinen durch das Laub
            vec3 color = mix(bark, green, crown * (1.0 - 0.25 * wood));
            float cover = max(wood, crown);
            result.rgb = mix(result.rgb, color, cover);
            result.a = max(result.a, cover);
        }
        return result;
    }

    // Grasbaeume: runde Schoepfe aus duennen, steifen Blaettern
    vec4 grassTrees(vec2 p, float size, float seed, float pixel) {
        float count = floor(TURN / (0.9 * size));
        float cell = floor(p.x / TURN * count);
        vec4 result = vec4(0.0);

        for (int k = -1; k <= 1; k++) {
            float index = cell + float(k);
            vec3 h = hash(vec3(mod(index, count), seed, 13.0));
            if (h.x > 0.6) {
                continue;
            }
            float radius = size * mix(0.45, 0.85, h.y);
            vec2 q = vec2(p.x - (index + 0.2 + 0.6 * h.z) / count * TURN,
                p.y - 0.55 * radius) / radius;
            float d = length(q);
            float angle = atan(q.x, q.y);
            float blade = noise(vec3(angle * 34.0, h.y * 50.0, seed));
            float reach = mix(0.35, 1.15, blade) * mix(1.0, 0.7, abs(angle) / 3.1416);
            float cover = 1.0 - smoothstep(reach - 0.12, reach + pixel / radius, d);
            // Unten haengen die trockenen Blaetter
            float dry = smoothstep(1.3, 2.0, abs(angle));
            vec3 color = mix(@colors.bush_shadow@, @colors.grass_tree@,
                (0.25 + 0.85 * blade) * smoothstep(0.0, 0.7, d + 0.2));
            color = mix(color, 0.6 * @colors.scrub@, 0.7 * dry);
            result = mix(result, vec4(color, 1.0), cover);
        }
        return result;
    }

    vec3 bushland(vec3 sky, vec3 d, float glow, float pixel) {
        vec2 p = vec2(atan(d.y, d.x) + 0.5 * TURN, d.z / length(d.xy));
        float size = @bush.height@;
        vec3 air = mix(@colors.horizon@, @colors.sun_edge@, 0.7 * glow);

        for (int layer = 0; layer < 3; layer++) {
            float near = float(layer) / 2.0;
            float haze = @bush.haze@ * (1.0 - 0.85 * near);
            float seed = 51.0 + 7.0 * float(layer);
            vec4 trees = gumTrees(p, size * mix(0.55, 1.0, near), seed, pixel);
            sky = mix(sky, mix(trees.rgb, air, haze), trees.a);

            // Gestruepp in trockenem Gruen und Strohgelb
            float low = size * mix(0.20, 0.12, near);
            float rough = leaves(p, 0.30 * size, seed + 2.0);
            float edge = low * (0.55 + 1.0 * rough);
            float cover = 1.0 - smoothstep(edge - pixel, edge + pixel, p.y);
            vec3 scrub = mix(@colors.bush_shadow@,
                mix(@colors.gum_leaves@, @colors.scrub@,
                    noise(vec3(p / size * 5.0, seed))),
                clamp(0.15 + 1.1 * rough * smoothstep(-0.2, 1.0, p.y / edge)
                    + 0.3 * noise(vec3(p / size * 60.0, seed)), 0.0, 1.0));
            sky = mix(sky, mix(scrub, air, haze), cover);

            if (layer > 0) {
                vec4 tufts = grassTrees(p, size * mix(0.17, 0.27, near),
                    seed + 4.0, pixel);
                sky = mix(sky, mix(tufts.rgb, air, haze), tufts.a);
            }
        }
        return sky;
    }
"""


# ------------------------------------------------------------
# Uluru (Ayers Rock) am Horizont: Tafelberg mit senkrechten Rinnen
# ------------------------------------------------------------

ROCK = """
    // Umriss von links (-1) nach rechts (1), Hoehe 0 bis 1
    float rockOutline(float x) {
        float left = smoothstep(-1.0, -0.72, x);
        float right = 1.0 - smoothstep(0.45, 1.0, x);
        float top = 0.90 + 0.10 * sin(2.2 * x + 1.9)
            + 0.07 * (noise(vec3(x * 5.0, 3.0, 5.0)) - 0.5)
            + 0.025 * (noise(vec3(x * 26.0, 8.0, 5.0)) - 0.5);
        return pow(left, 0.55) * pow(right, 0.75) * top;
    }

    vec3 rock(vec3 sky, vec3 d, float glow, float pixel) {
        float angle = atan(d.y, d.x) - radians(@rock.direction@);
        // Links im Bild liegt der groessere Winkel
        float x = -atan(sin(angle), cos(angle)) / @rock.half_width@;
        if (abs(x) >= 1.0) {
            return sky;
        }
        float y = d.z / length(d.xy) / @rock.height@;
        float outline = rockOutline(x);
        float soft = pixel / @rock.height@;
        float cover = 1.0 - smoothstep(outline - soft, outline + soft, y);

        // Rinnen laufen vom Gipfel herab und werden unten breiter
        float part = clamp(y / max(outline, 0.01), 0.0, 1.0);
        float wobble = 0.05 * noise(vec3(x * 9.0, y * 3.0, 2.0));
        float ribs = 0.6 * noise(vec3((x + wobble) * 24.0, y * 1.3, 11.0))
            + 0.4 * noise(vec3((x + wobble) * 62.0, y * 2.2, 17.0));
        float grain = noise(vec3(x * 150.0, y * 45.0, 23.0));
        float caves = smoothstep(0.66, 0.80, noise(vec3(x * 17.0, y * 7.0, 29.0)))
            * (1.0 - smoothstep(0.35, 0.7, part));

        // Oben faellt mehr Licht auf den runden Ruecken
        float light = 0.20 + 0.65 * smoothstep(0.25, 0.75, ribs)
            + 0.30 * smoothstep(0.65, 1.0, part) + 0.14 * (grain - 0.5);
        light *= 1.0 - 0.55 * caves;
        vec3 color = mix(@colors.rock_shadow@, @colors.rock@, clamp(light, 0.0, 1.0));

        vec3 air = mix(@colors.horizon@, @colors.sun_edge@, 0.7 * glow);
        color = mix(color, air, @rock.haze@);
        return mix(sky, color, cover);
    }
"""


DAY = SKY_COMMON + TREELINE + BUSH + ROCK + """
    uniform mat4 p3d_ViewMatrixInverse;
    uniform float floorHeight;

    // Weiche Wolken auf einer gedachten Decke, die langsam ziehen
    float clouds(vec3 d, float coverage) {
        vec3 q = vec3(d.xy / (d.z + 0.12) * @clouds.frequency@,
            0.02 * osg_FrameTime);
        q.x += @clouds.speed@ * osg_FrameTime;
        float v = 0.52 * noise(q) + 0.27 * noise(q * 2.1 + 9.0)
            + 0.14 * noise(q * 4.3 + 21.0) + 0.07 * noise(q * 8.9 + 37.0);
        float limit = 1.0 - coverage;
        return smoothstep(limit, limit + 0.30, v);
    }

    void main() {
        vec3 d = normalize(direction);
        // Unter dem Horizont gespiegelt, siehe NIGHT
        float height = d.z;
        // Wolken spiegeln sich nur im entfernten Boden
        float away_floor = (p3d_ViewMatrixInverse[3].z - floorHeight)
            / max(-height, 0.0001);
        bool below = height < 0.0;
        float visible = below ? @clouds.reflected@ * smoothstep(
            @clouds.reflected_from@, @clouds.reflected_to@, away_floor) : 1.0;
        float haze = below ? 0.12 : 0.30;
        d.z = abs(d.z);

        // Weicher Streifen statt einer Linie am Horizont
        vec3 color = mix(@colors.horizon@, @colors.zenith@, pow(d.z, @gradient@)
            * smoothstep(0.0, max(@horizon_softness@, 0.0001), d.z));
        // Sonne hinter den Wolken: Der weiche Rand geht in einen Lichtschein
        // ueber, der den Himmel einfaerbt.
        float angle = acos(clamp(dot(d, normalize(@sun.direction@)), -1.0, 1.0));
        float edge = @sun.softness@ + 1.5 * fwidth(angle) + 0.0005;
        float disc = 1.0 - smoothstep(@sun.radius@ - edge, @sun.radius@ + edge, angle);
        float away = max(angle - @sun.radius@, 0.0) / @sun.halo_width@;
        float halo = @sun.halo@ * (0.6 * exp(-2.5 * away) + 0.4 * exp(-0.7 * away));
        // Am Horizont faerbt der Schein auch den Boden, sonst gaebe es dort
        // eine Kante. Weiter vorn gilt die eingestellte Spiegelung.
        float sun = @sun.strength@ * mix(@sun.reflected@, 1.0,
            smoothstep(-@sun.horizon_blend@, 0.0, height));
        color = mix(color, @colors.sun_edge@, sun * halo);
        // Farbverlauf von der Mitte zum Rand
        vec3 face = mix(@colors.sun@, @colors.sun_edge@,
            smoothstep(0.45, 1.1, angle / @sun.radius@));
        color = mix(color, face, sun * disc);

        // Zum Horizont hin verschwinden die Wolken im Dunst
        float cloud = @clouds.strength@ * clouds(d, @clouds.coverage@)
            * smoothstep(below ? 0.0 : 0.02, haze, d.z);
        // Vor der Sonne ziehen zusaetzliche Wolken vorbei
        float near = angle / @sun.clouds.width@;
        cloud = max(cloud, @sun.strength@ * @sun.clouds.strength@
            * exp(-near * near) * smoothstep(0.02, 0.10, d.z)
            * clouds(d, @sun.clouds.coverage@));
        // Die Sonne faerbt sie ein und scheint durch sie hindurch
        vec3 lit = mix(@colors.clouds@, @colors.sun_edge@,
            clamp(sun * halo * 0.7, 0.0, 1.0));
        cloud *= 1.0 - @sun.clouds.translucency@ * sun * disc;
        color = mix(color, lit, visible * cloud);

        float reflected = below ? @jungle.reflected@ * smoothstep(
            @clouds.reflected_from@, @clouds.reflected_to@, away_floor) : 1.0;
        float pixel = 0.7 * length(fwidth(direction / length(direction)));
        if (@rock.strength@ * reflected > 0.0 && d.z < 1.2 * @rock.height@) {
            color = mix(color, rock(color, d, @sun.strength@ * halo, pixel),
                @rock.strength@ * reflected);
        }
        if (@jungle.strength@ * reflected > 0.0 && d.z < 2.0 * @jungle.height@) {
            color = mix(color, treeline(color, d, @sun.strength@ * halo, pixel),
                @jungle.strength@ * reflected);
        }

        if (@bush.strength@ * reflected > 0.0 && d.z < 1.3 * @bush.height@) {
            color = mix(color, bushland(color, d, @sun.strength@ * halo, pixel),
                @bush.strength@ * reflected);
        }

        if (direction.z < 0.0) {
            color = mix(color, groundColor.rgb, groundColor.w);
        }

        // Schatten unter den Baeumen, er faellt auch auf den Boden davor
        float reach = @jungle.height@
            * (below ? @jungle.shadow.floor@ : @jungle.shadow.trees@);
        float dark = d.z / reach;
        color = mix(color, @colors.jungle_shadow@,
            @jungle.strength@ * @jungle.shadow.strength@ * exp(-dark * dark));

        fragColor = vec4(color, 1.0);
    }
"""

# ------------------------------------------------------------
# Kraftpfeile unter dem Boden
# ------------------------------------------------------------

FORCE_ARROW_VERTEX = """
    #version 130

    uniform mat4 p3d_ModelViewProjectionMatrix;
    uniform mat4 p3d_ModelMatrix;

    in vec4 p3d_Vertex;
    in vec3 p3d_Normal;

    out vec3 worldPosition;
    out vec3 worldNormal;

    void main() {
        worldPosition = (p3d_ModelMatrix * p3d_Vertex).xyz;
        worldNormal = mat3(p3d_ModelMatrix) * p3d_Normal;
        gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    }
"""

# Die Pfeile liegen unter dem Boden. Damit Boden und Spiegelbild sie
# nicht verdecken, Hund und Gras aber schon, bekommen sie die Tiefe
# der Stelle, an der man durch den Boden auf sie blickt.
FORCE_ARROW_FRAGMENT = """
    #version 130

    uniform mat4 p3d_ViewMatrixInverse;
    uniform mat4 p3d_ViewProjectionMatrix;
    uniform float floorHeight;
    uniform vec3 arrowColor;
    uniform float onTop;

    in vec3 worldPosition;
    in vec3 worldNormal;

    out vec4 fragColor;

    void main() {
        vec3 eye = p3d_ViewMatrixInverse[3].xyz;
        vec3 seen = worldPosition;
        float plane = floorHeight + 0.002;
        if (onTop < 0.5 && eye.z > plane && seen.z < plane) {
            seen = mix(eye, seen, (eye.z - plane) / (eye.z - seen.z));
        }
        vec4 clip = p3d_ViewProjectionMatrix * vec4(seen, 1.0);
        gl_FragDepth = clamp(0.5 + 0.5 * clip.z / clip.w, 0.0, 1.0);
        // Vor alles andere, aber in sich richtig sortiert
        gl_FragDepth *= mix(1.0, 0.01, onTop);

        float facing = max(dot(normalize(worldNormal),
            normalize(eye - worldPosition)), 0.0);
        fragColor = vec4(arrowColor * (0.55 + 0.6 * facing), 1.0);
    }
"""


# Arten des Himmels, "pattern" in design/sky/
SKY_PATTERNS = {"night": NIGHT, "day": DAY}


def make_shader(design, vertex, fragment):
    return Shader.make(
        Shader.SL_GLSL,
        vertex=design.glsl(vertex),
        fragment=design.glsl(fragment),
    )


def choose_pattern(design, patterns):
    if design["pattern"] not in patterns:
        raise ValueError(
            f"{design.path}: 'pattern' muss einer dieser Werte sein: "
            + ", ".join(patterns)
        )
    return patterns[design["pattern"]]


# ------------------------------------------------------------
# Panda3D Mesh erzeugen
# ------------------------------------------------------------

def surface_name(mesh):
    """Farbname in design/dog/ nach der Helligkeit im Robotermodell."""
    material = getattr(mesh.visual, "material", None)

    if material is None:
        return "black_parts"

    brightness = float(np.mean(material.main_color[:3]))

    if brightness > 200:
        return "shell"
    if brightness > 100:
        return "joint"

    return "black_parts"


def create_robot_root(parent, dog):
    """Knoten fuer alle Teile des Hundes, sie erben seinen Shader."""
    root = parent.attachNewNode("Go2Root")
    # Am Elternknoten, damit das Spiegelbild den Wert aendern kann
    parent.setShaderInput("flip", 1.0)
    root.setShader(make_shader(
        dog,
        ROBOT_VERTEX,
        ROBOT_FRAGMENT + choose_pattern(dog, COAT_PATTERNS) + ROBOT_MAIN,
    ))
    return root


def create_panda_mesh(mesh, parent, body_name, dog):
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
    surface = surface_name(mesh)
    model.setShaderInput("baseColor", tuple(dog[f"colors.{surface}"]))
    model.setShaderInput("skin", float(surface != "black_parts"))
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


def create_force_arrow(parent, height, on_top=False):
    """Pfeil entlang z mit der Spitze im Ursprung, siehe place_arrow().

    Mit on_top ist er auch durch den Hund hindurch zu sehen.
    """
    angle = np.linspace(0, 2 * np.pi, 17)
    ring = np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=-1)
    top = ring + (0, 0, 1)
    tip = np.broadcast_to((0.0, 0.0, 1.0), ring.shape)

    def surface(name, *corners, normals=ring):
        """Jede Ecke hat eine Position und eine Normale je Ringpunkt."""
        rows = [
            np.concatenate([point[step:][:16], normals[step:][:16]], axis=-1)
            for point, step in corners
        ]
        vertices = np.stack(rows, axis=1).reshape(-1, 6).astype(np.float32)
        return triangle_node(name, vertices)

    arrow = parent.attachNewNode("force_arrow")
    arrow.attachNewNode(surface(
        "shaft", (ring, 0), (ring, 1), (top, 0), (ring, 1), (top, 1), (top, 0)
    ))
    head = arrow.attachNewNode(surface("head", (ring, 0), (ring, 1), (tip, 0)))
    head.attachNewNode(surface("base", (ring, 1), (ring, 0), (0 * ring, 0), normals=-tip))

    # Nach dem durchsichtigen Boden, die Spitze zuletzt
    arrow.setBin("fixed", 0)
    head.setBin("fixed", 1)
    arrow.setDepthWrite(on_top)
    arrow.setShaderInput("onTop", float(on_top))
    arrow.setShader(Shader.make(
        Shader.SL_GLSL, vertex=FORCE_ARROW_VERTEX, fragment=FORCE_ARROW_FRAGMENT
    ))
    arrow.setShaderInput("floorHeight", float(height))
    arrow.setShaderInput("arrowColor", FORCE_ARROW_COLOR)
    arrow.hide()
    return arrow


def create_grass(parent, height, design, half_size=50, tile=10):
    """Grasbueschel ohne Physik, in Kacheln, damit nur Sichtbares zaehlt."""
    random = np.random.default_rng(7)
    shadow_shader = make_shader(design, FLOOR_VERTEX, SHADOW_FRAGMENT)
    grass = parent.attachNewNode("grass")
    count = int(design["grass.tufts_per_m2"] * tile * tile)
    blades = design["grass.blades_per_tuft"]
    free_radius = design["grass.free_radius_at_start"]

    for corner in np.ndindex(2 * half_size // tile, 2 * half_size // tile):
        center = (np.array(corner) + random.random((count, 2))) * tile
        center -= half_size
        # Am Start steht der Hund frei.
        center = center[np.hypot(*center.T) > free_radius]

        size = random.uniform(*design["grass.height"], (len(center), 1))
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
        shadow.setShader(shadow_shader)

    grass.setTwoSided(True)
    grass.setShader(make_shader(design, GRASS_VERTEX, GRASS_FRAGMENT))


def create_shadow(parent, model, height, design):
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
    shadow.setShader(make_shader(design, FLOOR_VERTEX, SHADOW_FRAGMENT), 1)
    model.instanceTo(shadow)
    # Mit der fast flachen Matrix haelt Panda3D den Schatten sonst
    # manchmal faelschlich fuer unsichtbar.
    shadow.node().setBounds(OmniBoundingVolume())
    shadow.node().setFinal(True)


def create_sky(parent, height, design, floor):
    maker = CardMaker("sky")
    maker.setFrame(-1, 1, -1, 1)

    sky = parent.attachNewNode(maker.generate())
    sky.setShader(make_shader(
        design, SKY_VERTEX, choose_pattern(design, SKY_PATTERNS)
    ))
    sky.setShaderInput("floorHeight", float(height))
    sky.setShaderInput("groundColor", (
        *floor["colors.background"], 0.0 if floor["reflects_sky"] else 1.0,
    ))
    # Zuerst gezeichnet, alles andere liegt davor
    sky.setBin("background", 0)
    sky.setDepthTest(False)
    sky.setDepthWrite(False)
    sky.setTwoSided(True)
    sky.node().setBounds(OmniBoundingVolume())
    sky.node().setFinal(True)

    return sky


def create_floor(parent, robot_root, height, design):
    maker = CardMaker("floor")
    maker.setFrame(-50, 50, -50, 50)

    floor = parent.attachNewNode(maker.generate())
    floor.setP(90)
    floor.setZ(height)
    floor.setTwoSided(True)
    floor.setTransparency(TransparencyAttrib.MAlpha)
    floor.setShader(make_shader(
        design, FLOOR_VERTEX, choose_pattern(design, FLOOR_PATTERNS)
    ))

    if design["pattern"] == "outback":
        create_shadow(parent, robot_root, height, design)
        create_grass(parent, height, design)
        return floor

    if not design["reflects_robot"]:
        return floor

    # Derselbe Hund noch einmal, am Boden gespiegelt
    mirror = parent.attachNewNode("mirror")
    mirror.setZ(2.0 * height)
    mirror.setSz(-1.0)
    mirror.setShaderInput("flip", -1.0)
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

def place_arrow(arrow, tip, force):
    """Richtet den Pfeil entlang der Kraft aus, die Spitze liegt bei tip."""
    strength = float(np.linalg.norm(force))
    z = force / strength
    x = np.cross((0.0, 1.0, 0.0), z)
    x /= np.linalg.norm(x)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    matrix[:3, 3] = tip
    arrow.setMat(to_panda_matrix(matrix))

    length = FORCE_ARROW_SCALE * strength
    radius, head_length = FORCE_ARROW_HEAD
    size = min(1.0, 0.5 * length / head_length)
    shaft, head = arrow.getChildren()
    shaft.setPosHprScale(
        (0, 0, -length), (0, 0, 0),
        (FORCE_ARROW_RADIUS, FORCE_ARROW_RADIUS, length - size * head_length),
    )
    head.setPosHprScale(
        (0, 0, -size * head_length), (0, 0, 0),
        (size * radius, size * radius, size * head_length),
    )
    arrow.show()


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

    def update_force_arrows(self, dt):
        """Kraft des Bodens auf die Pfoten, ihre Summe zeigt nach unten."""
        blend = 1.0 - np.exp(-dt / FORCE_ARROW_SMOOTHING)
        total = np.zeros(3)

        for leg, arrow in self.force_arrows.items():
            force = self.force_arrow_vectors[leg]
            force += blend * (self.foot_force_vectors[leg] - force)
            strength = float(np.linalg.norm(force))

            if (
                not self.foot_contact_counts[leg]
                or strength < FORCE_ARROW_MINIMUM
            ):
                arrow.hide()
                continue

            total += force
            x, y = self.data.geom_xpos[self.foot_geom_ids[leg]][:2]
            ground = self.model.geom_pos[self.ground_geom_id][2]
            place_arrow(arrow, (x, y, ground), force)

        # Summe der gezeigten Pfotenkraefte als Kraft des Hundes auf den
        # Boden, m * (g - a). Im Stand ist das die Gewichtskraft m * g.
        if np.linalg.norm(total) < FORCE_ARROW_MINIMUM:
            self.total_force_arrow.hide()
            return

        center = self.data.subtree_com[self.root_body_id]
        place_arrow(
            self.total_force_arrow, center - FORCE_ARROW_SCALE * total, -total
        )

    def update_paw_prints(self, dt):
        """Laesst den Boden dort leuchten, wo eine Pfote aufsetzt."""
        self.paw_prints[:, 2] = np.minimum(
            self.paw_prints[:, 2] + dt / self.floor_design["paw_prints.duration"], 1.0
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

        x, y = self.data.xpos[self.root_body_id][:2]
        self.floor.setShaderInput("robotPosition", (float(x), float(y)))
        self.floor.setShaderInput(
            "pawPrints",
            PTA_LVecBase4f(
                [LVecBase4f(*map(float, paw)) for paw in self.paw_prints]
            ),
        )
