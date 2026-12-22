"""Write the PhysicsFC MJCF geometry and articulation to an Isaac Lab USD asset."""

from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics


def _values(text):
    return tuple(float(value) for value in text.split())


def _shoe_hull(mesh, asset_dir):
    import numpy as np
    from scipy.spatial import ConvexHull

    path = asset_dir / mesh.attrib["file"]
    with path.open() as source:
        points = np.asarray([_values(line[2:]) for line in source if line.startswith("v ")])
    points *= _values(mesh.get("scale", "1 1 1"))
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    index = {source: target for target, source in enumerate(hull.vertices)}
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = np.sum(np.cross(b - a, c - a) * hull.equations[:, :3], axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    return vertices.tolist(), [index[i] for i in faces.flatten()]


def _collider(stage, path, attrs, mesh_data):
    kind = attrs["type"]
    size = _values(attrs.get("size", ""))
    pos = Gf.Vec3d(*_values(attrs.get("pos", "0 0 0")))
    if kind == "sphere":
        shape = UsdGeom.Sphere.Define(stage, path)
        shape.CreateRadiusAttr(size[0])
        shape.AddTranslateOp().Set(pos)
    elif kind == "box":
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(2.0)
        shape.AddTranslateOp().Set(pos)
        shape.AddScaleOp().Set(Gf.Vec3d(*size))
    elif kind == "capsule":
        endpoints = _values(attrs["fromto"])
        a, b = Gf.Vec3d(*endpoints[:3]), Gf.Vec3d(*endpoints[3:])
        axis = b - a
        shape = UsdGeom.Capsule.Define(stage, path)
        shape.CreateAxisAttr("Z")
        shape.CreateRadiusAttr(size[0])
        shape.CreateHeightAttr(axis.GetLength())
        shape.AddTranslateOp().Set((a + b) * 0.5)
        shape.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0, 0, 1), axis).GetQuat())
    elif kind == "mesh":
        shape = UsdGeom.Mesh.Define(stage, path)
        vertices, faces = mesh_data[attrs["mesh"]]
        shape.CreatePointsAttr(vertices)
        shape.CreateFaceVertexCountsAttr([3] * (len(faces) // 3))
        shape.CreateFaceVertexIndicesAttr(faces)
        shape.CreateSubdivisionSchemeAttr("none")
        shape.AddTranslateOp().Set(pos)
        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
    else:
        raise ValueError(f"Unsupported PhysicsFC collider {kind} at {path}")
    prim = shape.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(float(attrs["density"]))


def _joint(stage, path, name, offset, parent, child, joint_defs):
    if len(joint_defs) == 1:
        definition = joint_defs[0]
        joint = UsdPhysics.RevoluteJoint.Define(stage, path.AppendChild(definition.name))
        joint.CreateAxisAttr({"1 0 0": "X", "0 1 0": "Y", "0 0 1": "Z"}[definition.axis])
        joint.CreateLowerLimitAttr(definition.limits_deg[0])
        joint.CreateUpperLimitAttr(definition.limits_deg[1])
        backend_names = (definition.name,)
    elif len(joint_defs) == 3:
        joint_name = f"{name}_joint"
        joint = UsdPhysics.Joint.Define(stage, path.AppendChild(joint_name))
        for axis in ("transX", "transY", "transZ"):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            limit.CreateLowAttr(1)
            limit.CreateHighAttr(-1)
        for axis, definition in zip(("rotX", "rotY", "rotZ"), joint_defs, strict=True):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            limit.CreateLowAttr(definition.limits_deg[0])
            limit.CreateHighAttr(definition.limits_deg[1])
            UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis).CreateTypeAttr("force")
        backend_names = tuple(f"{joint_name}:{axis}" for axis in range(3))
    else:
        joint = UsdPhysics.FixedJoint.Define(stage, path.AppendChild(f"{name}_joint"))
        backend_names = ()
    joint.CreateBody0Rel().SetTargets([parent])
    joint.CreateBody1Rel().SetTargets([child])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*offset))
    joint.CreateCollisionEnabledAttr(False)
    return backend_names


def write_humanoid(scene, path: Path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    model = UsdGeom.Xform.Define(stage, "/Humanoid")
    stage.SetDefaultPrim(model.GetPrim())
    root_path = model.GetPath()
    joints_path = root_path.AppendChild("Joints")
    UsdGeom.Scope.Define(stage, joints_path)
    settings = {joint.name: joint for joint in scene.joints}
    mesh_data = {
        mesh.attrib["name"]: _shoe_hull(mesh, scene.asset.parent)
        for mesh in scene.xml.findall("./asset/mesh")
    }
    geom_defaults = scene.xml.find("./default/default[@class='body']/geom").attrib
    backend_names = []

    def add_body(node, parent, parent_position):
        name = node.attrib["name"]
        body_path = root_path.AppendChild(name)
        offset = _values(node.get("pos", "0 0 0")) if parent is not None else (0.0, 0.0, 0.0)
        position = parent_position + Gf.Vec3d(*offset)
        body = UsdGeom.Xform.Define(stage, body_path)
        body.AddTranslateOp().Set(position)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        if parent is None:
            UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
        else:
            joints = [settings[j.attrib["name"]] for j in node.findall("joint")]
            backend_names.extend(_joint(stage, joints_path, name, offset, parent, body_path, joints))
        for geom in node.findall("geom"):
            _collider(stage, body_path.AppendChild(geom.attrib["name"]), geom_defaults | geom.attrib, mesh_data)
        for child in node.findall("body"):
            add_body(child, body_path, position)

    add_body(scene.character, None, Gf.Vec3d(0))
    stage.GetRootLayer().Save()
    return backend_names
