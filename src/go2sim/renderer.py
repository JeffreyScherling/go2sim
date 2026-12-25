import numpy as np

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LMatrix4f,
    Shader,
)


# ------------------------------------------------------------
# Dalmatiner-Shader
# ------------------------------------------------------------

DALMATINER_SHADER = Shader.make(
    Shader.SL_GLSL,

    vertex="""
    #version 130

    uniform mat4 p3d_ModelViewProjectionMatrix;

    in vec4 p3d_Vertex;

    out vec3 localPosition;

    void main() {
        localPosition = p3d_Vertex.xyz;
        gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    }
    """,

    fragment="""
    #version 130

    in vec3 localPosition;

    out vec4 fragColor;

    float hash(vec3 p) {
        p = fract(p * 0.3183099 + vec3(0.1));
        p *= 17.0;

        return fract(
            p.x * p.y * p.z * (p.x + p.y + p.z)
        );
    }

    void main() {
        vec3 p = localPosition * 28.0;
        vec3 cell = floor(p);
        vec3 f = fract(p);

        float minDist = 10.0;

        for (int x = -1; x <= 1; x++) {
            for (int y = -1; y <= 1; y++) {
                for (int z = -1; z <= 1; z++) {

                    vec3 offset = vec3(
                        float(x),
                        float(y),
                        float(z)
                    );

                    vec3 randomPoint = vec3(
                        hash(cell + offset),
                        hash(cell + offset + 17.0),
                        hash(cell + offset + 31.0)
                    );

                    randomPoint = 0.15 + randomPoint * 0.7;

                    float dist = length(
                        offset + randomPoint - f
                    );

                    minDist = min(minDist, dist);
                }
            }
        }

        float spots = smoothstep(
            0.28,
            0.36,
            minDist
        );

        vec3 whiteFur = vec3(
            0.94,
            0.93,
            0.88
        );

        vec3 blackSpots = vec3(
            0.025,
            0.025,
            0.025
        );

        vec3 color = mix(
            blackSpots,
            whiteFur,
            spots
        );

        fragColor = vec4(color, 1.0);
    }
    """,
)


# ------------------------------------------------------------
# Rasen-Shader
# ------------------------------------------------------------

GRASS_SHADER = Shader.make(
    Shader.SL_GLSL,

    vertex="""
    #version 130

    uniform mat4 p3d_ModelViewProjectionMatrix;

    in vec4 p3d_Vertex;
    in vec2 p3d_MultiTexCoord0;

    out vec2 uv;

    void main() {
        uv = p3d_MultiTexCoord0;

        gl_Position = (
            p3d_ModelViewProjectionMatrix
            * p3d_Vertex
        );
    }
    """,

    fragment="""
    #version 130

    in vec2 uv;

    out vec4 fragColor;

    float hash(vec2 p) {
        return fract(
            sin(dot(p, vec2(127.1, 311.7)))
            * 43758.5453
        );
    }

    void main() {
        vec2 p = uv * 500.0;

        vec2 cell = floor(p);
        vec2 f = fract(p);

        float noise = hash(cell);
        float blade = hash(cell + 17.3);

        float stripe = 1.0 - smoothstep(
            0.0,
            0.45,
            abs(f.x - blade) * (1.0 + noise)
        );

        float variation = hash(floor(p * 0.15));

        vec3 darkGrass = vec3(
            0.10,
            0.27,
            0.07
        );

        vec3 lightGrass = vec3(
            0.30,
            0.48,
            0.13
        );

        vec3 grass = mix(
            darkGrass,
            lightGrass,
            variation
        );

        grass += stripe * vec3(
            0.08,
            0.12,
            0.025
        );

        fragColor = vec4(grass, 1.0);
    }
    """,
)


# ------------------------------------------------------------
# Panda3D Mesh erzeugen
# ------------------------------------------------------------

def create_panda_mesh(mesh, parent):
    vertex_data = GeomVertexData(
        "Go2Mesh",
        GeomVertexFormat.getV3c4(),
        Geom.UHStatic,
    )

    vertex_writer = GeomVertexWriter(
        vertex_data,
        "vertex",
    )

    color_writer = GeomVertexWriter(
        vertex_data,
        "color",
    )

    for vertex in mesh.vertices:
        vertex_writer.addData3f(
            float(vertex[0]),
            float(vertex[1]),
            float(vertex[2]),
        )

        color_writer.addData4f(
            1.0,
            1.0,
            1.0,
            1.0,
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
    model.setShader(DALMATINER_SHADER)

    return model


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
