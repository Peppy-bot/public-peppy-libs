//! The meshes that MoveIt's mesh filter draws, as geometric_shapes 2.3.4 meshes them: a
//! box has its 8 corners and 12 triangles, each vertex normal along its diagonal; a
//! sphere and a cylinder have geometric_shapes' vertices and triangles, in its order,
//! wound and normal facing out; an STL element's vertices merge within 0.1 mm as MoveIt
//! merges a link's, each triangle keeping its winding; a mesh element stands where its
//! surface does, scaled and moved by its origin; a mirrored mesh element winds outward;
//! each piece of a chain and of a part it carries, each link of the body, and each shape,
//! holds the mesh of its element, a shape's unmerged; and each mesh's bounding sphere is
//! about the mean of its vertices and reaches the farthest one.

use chain_kinematics::{ChainSpec, JointSelection};
use collision_geometry::chain::{BodyGeometry, ChainGeometry};
use collision_geometry::filter_mesh::FilterMesh;
use collision_geometry::nalgebra::{Isometry3, Point3, Vector3};
use collision_geometry::shapes::Shape;
use collision_geometry::urdf_collision::{Collision, UrdfCollisions};

/// How far a computed coordinate may stray from its expected value.
const TOLERANCE: f64 = 1e-12;

/// The distance, in meters, within which MoveIt merges the vertices of a robot link's mesh.
const MERGE_DISTANCE_M: f64 = 1e-4;

/// Each normal of `mesh` is a unit vector or zero.
fn assert_unit_or_zero(mesh: &FilterMesh) {
    for normal in mesh.normals() {
        let norm = normal.norm();
        assert!(
            *normal == Vector3::zeros() || (norm - 1.0).abs() < TOLERANCE,
            "the normal {normal} is {norm} long"
        );
    }
}

/// The corners of each triangle of `mesh`.
fn corners(mesh: &FilterMesh) -> Vec<[Point3<f64>; 3]> {
    mesh.triangles()
        .iter()
        .map(|triangle| triangle.map(|v| mesh.vertices()[v as usize]))
        .collect()
}

/// Every triangle of `mesh`, a convex body about the origin, is wound to face out, and
/// every vertex normal points out.
fn assert_faces_out(mesh: &FilterMesh) {
    for [a, b, c] in corners(mesh) {
        let centroid = (a.coords + b.coords + c.coords) / 3.0;
        assert!(
            (a - b).cross(&(b - c)).dot(&centroid) > 0.0,
            "the triangle {a} {b} {c} faces in"
        );
    }
    for (vertex, normal) in mesh.vertices().iter().zip(mesh.normals()) {
        assert!(
            normal.dot(&vertex.coords) > 0.0,
            "the normal {normal} of {vertex} points in"
        );
    }
}

/// A box has geometric_shapes' 8 corners, each shared by the triangles about it, and its
/// 12 triangles, and each vertex normal runs along the box's diagonal through the vertex,
/// its sides of three lengths.
#[test]
fn a_box_has_eight_shared_corners_and_twelve_triangles_each_normal_along_its_diagonal() {
    let size = [0.4, 0.2, 0.1];
    let shape = Shape::cuboid(size).expect("a box");
    let mesh = shape.filter_mesh();
    let [x, y, z] = size.map(|side| side / 2.0);
    let expected = [
        [-x, -y, -z],
        [x, -y, -z],
        [x, -y, z],
        [-x, -y, z],
        [-x, y, z],
        [-x, y, -z],
        [x, y, z],
        [x, y, -z],
    ];
    assert_eq!(mesh.vertices(), expected.map(Point3::from));
    assert_eq!(
        mesh.triangles(),
        [
            [0, 1, 2],
            [2, 3, 0],
            [4, 3, 2],
            [2, 6, 4],
            [7, 6, 2],
            [2, 1, 7],
            [3, 4, 5],
            [5, 0, 3],
            [0, 5, 7],
            [7, 1, 0],
            [7, 5, 4],
            [4, 6, 7],
        ]
    );
    for (vertex, normal) in mesh.vertices().iter().zip(mesh.normals()) {
        let diagonal = vertex.coords.map(f64::signum) / 3.0_f64.sqrt();
        assert!(
            (normal - diagonal).norm() < TOLERANCE,
            "the normal {normal} of {vertex} leaves the diagonal {diagonal}"
        );
    }
    assert_faces_out(mesh);
}

/// A sphere and a cylinder have as many vertices and triangles as geometric_shapes gives
/// them, counted by hand from its tessellation, at its fewest divisions and at more; each
/// vertex lies on the surface, and each triangle and each normal faces out.
#[test]
fn a_sphere_and_a_cylinder_have_geometric_shapes_vertices_and_triangles() {
    // A sphere has rings times segments vertices and the two poles, and twice as many
    // triangles. At a radius of 5 mm it has the fewest, 6 rings of 6 segments; at 6.25 cm,
    // 12 rings (12.5 cm in steps of 1 cm, rounded down) of 39 segments (the equator's
    // 39.27 cm, rounded); at 7 cm, 14 rings of 44 segments (43.98 cm rounded, where
    // rounding down gives 43).
    for (radius, vertices, triangles) in [(0.005, 38, 72), (0.0625, 470, 936), (0.07, 618, 1232)] {
        let shape = Shape::sphere(radius).expect("a sphere");
        let mesh = shape.filter_mesh();
        assert_eq!(
            (mesh.vertices().len(), mesh.triangles().len()),
            (vertices, triangles),
            "a sphere of radius {radius}"
        );
        for vertex in mesh.vertices() {
            assert!((vertex.coords.norm() - radius).abs() < TOLERANCE);
        }
        assert_unit_or_zero(mesh);
        assert_faces_out(mesh);
    }
    // A cylinder has a rim of its sides atop each of its bands and below the last, and the
    // two cap centers, and two triangles per side per band and one per side per cap. A
    // band is at most a side's arc long: 6 sides, the fewest, of 1.05 cm arcs and 29 bands
    // at a radius of 1 cm and a length of 30 cm; 7 sides of 5.6 cm and 5 bands at 6.25 cm
    // and 25 cm; 50 sides of 6.3 cm and 16 bands at 50 cm and 1 m.
    for (radius, length, vertices, triangles) in [
        (0.01, 0.3, 182, 360),
        (0.0625, 0.25, 44, 84),
        (0.5, 1.0, 852, 1700),
    ] {
        let shape = Shape::cylinder(radius, length).expect("a cylinder");
        let mesh = shape.filter_mesh();
        assert_eq!(
            (mesh.vertices().len(), mesh.triangles().len()),
            (vertices, triangles),
            "a cylinder of radius {radius} and length {length}"
        );
        for vertex in mesh.vertices() {
            let across = vertex.coords.xy().norm();
            assert!(across < TOLERANCE || (across - radius).abs() < TOLERANCE);
            assert!(vertex.z.abs() <= length / 2.0 + TOLERANCE);
        }
        assert_unit_or_zero(mesh);
        assert_faces_out(mesh);
    }
}

/// The vertex `index` of `mesh` lies at `expected`.
fn assert_vertex(mesh: &FilterMesh, index: usize, expected: [f64; 3]) {
    let vertex = mesh.vertices()[index];
    assert!(
        (vertex - Point3::from(expected)).norm() < TOLERANCE,
        "vertex {index} lies at {vertex}, not {expected:?}"
    );
}

/// A sphere and a cylinder lay out their vertices and triangles in geometric_shapes'
/// order, read off its tessellation by hand. A sphere of radius 6.25 cm has 12 rings of
/// 39 segments from its north pole down, each ring's first vertex on the x axis's side,
/// the poles last; two triangles per segment of each band between two rings, then a
/// triangle per segment about each pole. A cylinder of radius 6.25 cm and 25 cm long has
/// 6 rims of 7 sides from its top down, 5 cm apart, each rim's first vertex on the x
/// axis's side, the cap centers last; a triangle per side of the top cap, then of the
/// bottom cap, then two per side of each band.
#[test]
fn a_sphere_and_a_cylinder_lay_out_geometric_shapes_vertices_and_triangles() {
    use std::f64::consts::PI;
    let radius = 0.0625;
    let shape = Shape::sphere(radius).expect("a sphere");
    let sphere = shape.filter_mesh();
    let (polar, azimuth) = (PI / 13.0, 2.0 * PI / 39.0);
    assert_vertex(sphere, 0, [radius * polar.sin(), 0.0, radius * polar.cos()]);
    let (second_ring, second_segment) = (2.0 * polar, azimuth);
    assert_vertex(
        sphere,
        40,
        [
            radius * second_ring.sin() * second_segment.cos(),
            radius * second_ring.sin() * second_segment.sin(),
            radius * second_ring.cos(),
        ],
    );
    assert_vertex(sphere, 468, [0.0, 0.0, radius]);
    assert_vertex(sphere, 469, [0.0, 0.0, -radius]);
    let triangles = sphere.triangles();
    assert_eq!(triangles[..2], [[0, 39, 1], [1, 39, 40]]);
    assert_eq!(triangles[76..78], [[38, 77, 0], [0, 77, 39]]);
    assert_eq!(triangles[858..860], [[468, 0, 1], [429, 469, 430]]);
    assert_eq!(triangles[934..936], [[468, 38, 0], [467, 469, 429]]);

    let shape = Shape::cylinder(radius, 0.25).expect("a cylinder");
    let cylinder = shape.filter_mesh();
    let side = 2.0 * PI / 7.0;
    assert_vertex(cylinder, 0, [radius, 0.0, 0.125]);
    assert_vertex(
        cylinder,
        8,
        [radius * side.cos(), radius * side.sin(), 0.075],
    );
    assert_vertex(cylinder, 35, [radius, 0.0, -0.125]);
    assert_vertex(cylinder, 42, [0.0, 0.0, 0.125]);
    assert_vertex(cylinder, 43, [0.0, 0.0, -0.125]);
    let triangles = cylinder.triangles();
    assert_eq!(triangles[0], [42, 0, 1]);
    assert_eq!(triangles[6], [42, 6, 0]);
    assert_eq!(triangles[7], [43, 36, 35]);
    assert_eq!(triangles[13], [43, 35, 41]);
    assert_eq!(triangles[14..16], [[1, 0, 7], [1, 7, 8]]);
}

/// The directory of the collision meshes of robot_description's OpenArm v1.
fn openarm_v1_meshes() -> String {
    robot_description::model("openarm_v1")
        .expect("robot_description bundles OpenArm v1")
        .directory()
        .join("meshes")
        .to_str()
        .expect("the model's directory is UTF-8")
        .to_owned()
}

/// The collision element of a link whose only element is OpenArm v1's `link6_symp.stl`,
/// with the origin attributes `origin` and the scale `scale`.
fn link6_element(origin: &str, scale: &str) -> Collision {
    let urdf = format!(
        r#"<robot name="t"><link name="part"><collision><origin {origin}/>
           <geometry><mesh filename="package://openarm/meshes/link6_symp.stl" scale="{scale}"/>
           </geometry></collision></link></robot>"#
    );
    UrdfCollisions::from_urdf(&urdf)
        .expect("parse")
        .collisions_of("part")[0]
        .clone()
}

/// Each corner of each triangle of `mesh` lies within the merge distance of the corner of
/// the same triangle of `surface`, three corners per triangle, in `order`.
fn assert_within_a_merge_of(mesh: &FilterMesh, surface: &[Point3<f64>], order: [usize; 3]) {
    assert_eq!(mesh.triangles().len() * 3, surface.len());
    for (t, triangle) in corners(mesh).iter().enumerate() {
        for (corner, k) in triangle.iter().zip(order) {
            let on_surface = surface[3 * t + k];
            assert!(
                (corner - on_surface).norm() <= MERGE_DISTANCE_M + TOLERANCE,
                "triangle {t} puts {corner} off {on_surface}"
            );
        }
    }
}

/// OpenArm v1's `link6_symp.stl` at its URDF's scale, millimeters to meters, has the 286
/// vertices MoveIt keeps of the 302 distinct positions of its file's corners, each two more
/// than 0.1 mm apart, and each triangle the corners of its facet in the file's order, each
/// within 0.1 mm.
#[test]
fn an_stl_elements_vertices_merge_and_each_triangle_keeps_its_winding() {
    let meshes = openarm_v1_meshes();
    let element = link6_element(r#"xyz="0 0 0" rpy="0 0 0""#, "0.001 0.001 0.001");
    let mesh = FilterMesh::of_collision(&element, &meshes).expect("the mesh reads");
    assert_eq!(mesh.vertices().len(), 286);
    for (i, a) in mesh.vertices().iter().enumerate() {
        for b in &mesh.vertices()[i + 1..] {
            assert!(
                (a - b).norm() > MERGE_DISTANCE_M,
                "{a} and {b} stand within 0.1 mm"
            );
        }
    }
    let surface = element.surface(&meshes).expect("the mesh reads");
    assert_within_a_merge_of(&mesh, &surface, [0, 1, 2]);
    assert_unit_or_zero(&mesh);
}

/// A mesh element's mesh is the mesh of the same element at the identity moved and turned
/// by its origin, normals turned too, its triangles within 0.1 mm of its surface's, scaled
/// componentwise with two components negative.
#[test]
fn a_mesh_element_stands_where_its_surface_does() {
    let meshes = openarm_v1_meshes();
    let scale = "0.001 -0.001 -0.002";
    let element = link6_element(r#"xyz="0.1 -0.2 0.3" rpy="0.4 -0.5 0.6""#, scale);
    let mesh = FilterMesh::of_collision(&element, &meshes).expect("the mesh reads");
    let unmoved =
        FilterMesh::of_collision(&link6_element(r#"xyz="0 0 0" rpy="0 0 0""#, scale), &meshes)
            .expect("the mesh reads");
    assert_eq!(mesh.triangles(), unmoved.triangles());
    for ((vertex, normal), (unmoved_vertex, unturned)) in mesh
        .vertices()
        .iter()
        .zip(mesh.normals())
        .zip(unmoved.vertices().iter().zip(unmoved.normals()))
    {
        assert!((vertex - element.origin * unmoved_vertex).norm() < TOLERANCE);
        assert!((normal - element.origin.rotation * unturned).norm() < TOLERANCE);
    }
    let surface = element.surface(&meshes).expect("the mesh reads");
    assert_within_a_merge_of(&mesh, &surface, [0, 1, 2]);
}

/// The volume `mesh` bounds, signed: positive when its triangles wind outward.
fn signed_volume(mesh: &FilterMesh) -> f64 {
    corners(mesh)
        .iter()
        .map(|[a, b, c]| a.coords.dot(&b.coords.cross(&c.coords)) / 6.0)
        .sum()
}

/// OpenArm v2's left `link1` is its right `link1` mirrored by `scale="1 -1 1"`. Each winds
/// outward: a positive volume, the two alike, and most vertex normals pointing away from
/// the mesh's centroid. The left one's triangles are its surface's, each with its corners
/// reversed, each corner within 0.1 mm.
#[test]
fn a_mirrored_mesh_element_winds_outward_as_its_file_does() {
    let model =
        robot_description::model("openarm_v2").expect("robot_description bundles OpenArm v2");
    let meshes = model.directory().join("meshes");
    let meshes = meshes.to_str().expect("the model's directory is UTF-8");
    let collisions = UrdfCollisions::from_urdf(model.description().urdf()).expect("parse");
    let [left, right] = ["openarm_left_link1", "openarm_right_link1"].map(|link| {
        let element = collisions.collisions_of(link)[0].clone();
        let mesh = FilterMesh::of_collision(&element, meshes).expect("the mesh reads");
        (element, mesh)
    });
    let volumes = [&left, &right].map(|(_, mesh)| signed_volume(mesh));
    assert!(
        volumes[0] > 0.0 && volumes[1] > 0.0,
        "the volumes {volumes:?}"
    );
    assert!(
        (volumes[0] - volumes[1]).abs() < TOLERANCE,
        "the volumes {volumes:?}"
    );
    for (element, mesh) in [&left, &right] {
        let count = mesh.vertices().len() as f64;
        let centroid = mesh
            .vertices()
            .iter()
            .fold(Vector3::zeros(), |sum, v| sum + v.coords)
            / count;
        let outward = mesh
            .vertices()
            .iter()
            .zip(mesh.normals())
            .filter(|(vertex, normal)| (vertex.coords - centroid).dot(normal) > 0.0)
            .count();
        assert!(
            outward * 2 > mesh.vertices().len(),
            "{}: {outward} of {} normals point outward",
            element.link,
            mesh.vertices().len()
        );
    }
    let (element, mesh) = &left;
    let surface = element.surface(meshes).expect("the mesh reads");
    assert_within_a_merge_of(mesh, &surface, [2, 1, 0]);
}

/// A chain of two revolute joints about z, the second 30 cm out, whose first link holds
/// no collision element and carries a finger on a revolute joint off the chain's path,
/// on a root with a cylinder and a torso fixed above it.
const FILTERED_ROBOT: &str = r#"<robot name="filtered">
    <link name="base">
      <collision><origin xyz="0 0 -0.1"/>
        <geometry><cylinder radius="0.2" length="0.1"/></geometry></collision>
    </link>
    <link name="torso">
      <collision><geometry><sphere radius="0.05"/></geometry></collision>
    </link>
    <link name="link_1"/>
    <link name="link_2">
      <collision><origin xyz="0.05 0 0" rpy="0 0 0.3"/>
        <geometry><box size="0.1 0.04 0.04"/></geometry></collision>
    </link>
    <link name="finger">
      <collision><origin xyz="0 0 0.02"/>
        <geometry><box size="0.02 0.02 0.04"/></geometry></collision>
    </link>
    <joint name="torso_mount" type="fixed">
      <origin xyz="0 0 0.5" rpy="0 0 1"/>
      <parent link="base"/><child link="torso"/>
    </joint>
    <joint name="joint_1" type="revolute">
      <parent link="base"/><child link="link_1"/><axis xyz="0 0 1"/>
      <limit lower="-3" upper="3" effort="1" velocity="1"/>
    </joint>
    <joint name="joint_2" type="revolute">
      <origin xyz="0.3 0 0"/>
      <parent link="link_1"/><child link="link_2"/><axis xyz="0 0 1"/>
      <limit lower="-3" upper="3" effort="1" velocity="1"/>
    </joint>
    <joint name="finger_joint" type="revolute">
      <origin xyz="0.1 0.05 0"/>
      <parent link="link_1"/><child link="finger"/><axis xyz="1 0 0"/>
      <limit lower="0" upper="1" effort="1" velocity="1"/>
    </joint>
  </robot>"#;

/// The mesh of the only collision element of `link` of the filtered robot.
fn mesh_of(collisions: &UrdfCollisions, link: &str) -> FilterMesh {
    FilterMesh::of_collision(collisions.collisions_of(link)[0], "").expect("a primitive")
}

/// Each piece of a chain's link, each part it carries and each link of the body holds
/// the mesh of its element in its link's frame; the placed chain gives each piece's mesh
/// with its link's pose, and the body each with its link's frame in the root's; a box
/// element's mesh is the box shape's moved by its origin, normals turned; and a mesh
/// shape's has its vertices and triangles as given, two vertices 0.05 mm apart unmerged.
#[test]
fn each_piece_part_body_link_and_shape_holds_the_mesh_of_its_element() {
    let collisions = UrdfCollisions::from_urdf(FILTERED_ROBOT).expect("parse");
    let chain = ChainGeometry::<2>::from_urdf(
        FILTERED_ROBOT,
        "",
        &ChainSpec {
            base_link: None,
            tip_link: "link_2",
            joints: JointSelection::PathOrder,
        },
    )
    .expect("the chain fits");
    let [link] = chain.links() else {
        panic!("one link with collision elements: {:?}", chain.links());
    };
    let [piece] = link.pieces() else {
        panic!("one piece: {:?}", link.pieces());
    };
    assert_eq!(piece.filter_mesh(), &mesh_of(&collisions, "link_2"));
    let origin = piece.element().origin;
    let shape = Shape::cuboid([0.1, 0.04, 0.04]).expect("a box");
    let unplaced = shape.filter_mesh();
    for (i, (vertex, normal)) in piece
        .filter_mesh()
        .vertices()
        .iter()
        .zip(piece.filter_mesh().normals())
        .enumerate()
    {
        assert!((vertex - origin * unplaced.vertices()[i]).norm() < TOLERANCE);
        assert!((normal - origin.rotation * unplaced.normals()[i]).norm() < TOLERANCE);
    }

    let q = [0.4, -0.2];
    let placed = chain.place(&q);
    let [(placed_mesh, pose)] = placed.filter_meshes().collect::<Vec<_>>()[..] else {
        panic!("one mesh of the placed chain");
    };
    assert!(std::ptr::eq(placed_mesh, piece.filter_mesh()));
    let link_pose = chain.chain().at(&q).link_pose_root(link.segment()) * link.offset();
    assert!((pose.to_homogeneous() - link_pose.to_homogeneous()).norm() < TOLERANCE);

    let [part] = chain.carried() else {
        panic!("one carried part: {:?}", chain.carried());
    };
    assert_eq!(part.filter_meshes(), [mesh_of(&collisions, "finger")]);

    let body = BodyGeometry::from_urdf(FILTERED_ROBOT, "").expect("the body fits");
    let held: Vec<(&FilterMesh, Isometry3<f64>)> = body.filter_meshes().collect();
    let [(base_mesh, base_frame), (torso_mesh, torso_frame)] = held[..] else {
        panic!("one mesh of the base and one of the torso: {held:?}");
    };
    assert_eq!(base_frame, Isometry3::identity());
    assert_eq!(base_mesh, &mesh_of(&collisions, "base"));
    let mount = Isometry3::new(Vector3::new(0.0, 0.0, 0.5), Vector3::z() * 1.0);
    assert!((torso_frame.to_homogeneous() - mount.to_homogeneous()).norm() < TOLERANCE);
    assert_eq!(torso_mesh, &mesh_of(&collisions, "torso"));

    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5e-4, 0.0, 0.0],
    ]
    .map(Point3::from)
    .to_vec();
    let triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    let tetrahedron = Shape::mesh(vertices.clone(), triangles.clone()).expect("a closed mesh");
    assert_eq!(tetrahedron.filter_mesh().vertices(), vertices);
    assert_eq!(tetrahedron.filter_mesh().triangles(), triangles);
    assert_unit_or_zero(tetrahedron.filter_mesh());
}

/// The bounding sphere of `mesh` is about the mean of its vertices, and its radius is the
/// distance to the farthest one.
fn assert_bounded(mesh: &FilterMesh, name: &str) {
    let (center, radius) = mesh.bounding_sphere();
    let mean = mesh
        .vertices()
        .iter()
        .fold(Vector3::zeros(), |sum, v| sum + v.coords)
        / mesh.vertices().len() as f64;
    assert!(
        (center.coords - mean).norm() < TOLERANCE,
        "{name}: the center {center} off the mean {mean}"
    );
    let farthest = mesh
        .vertices()
        .iter()
        .map(|v| (v - center).norm())
        .fold(0.0, f64::max);
    assert_eq!(farthest, radius, "{name}");
}

/// Each mesh's bounding sphere is about the mean of its vertices and reaches the farthest
/// one: a box, a sphere, a cylinder and a closed mesh; OpenArm v1's `link6_symp.stl`
/// scaled and moved by a turned origin; a box element moved by its origin; and each
/// collision element of OpenArm v2.
#[test]
fn each_mesh_s_bounding_sphere_is_about_its_vertices_mean_and_reaches_the_farthest() {
    let shapes = [
        Shape::cuboid([0.1, 0.2, 0.3]),
        Shape::sphere(0.07),
        Shape::cylinder(0.05, 0.3),
        Shape::mesh(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
            .map(Point3::from)
            .to_vec(),
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        ),
    ]
    .map(|shape| shape.expect("a shape"));
    for shape in &shapes {
        assert_bounded(shape.filter_mesh(), &format!("{:?}", shape.kind()));
    }
    let moved = link6_element(
        r#"xyz="0.1 -0.2 0.3" rpy="0.4 -0.5 0.6""#,
        "0.001 -0.001 -0.002",
    );
    let moved = FilterMesh::of_collision(&moved, &openarm_v1_meshes()).expect("the mesh reads");
    assert_bounded(&moved, "link6_symp.stl moved");
    let filtered = UrdfCollisions::from_urdf(FILTERED_ROBOT).expect("parse");
    assert_bounded(&mesh_of(&filtered, "link_2"), "link_2's box");
    let model =
        robot_description::model("openarm_v2").expect("robot_description bundles OpenArm v2");
    let meshes = model.directory().join("meshes");
    let meshes = meshes.to_str().expect("the model's directory is UTF-8");
    let collisions = UrdfCollisions::from_urdf(model.description().urdf()).expect("parse");
    for link in collisions.collision_link_names() {
        for element in collisions.collisions_of(&link) {
            let mesh = FilterMesh::of_collision(element, meshes).expect("the mesh reads");
            assert_bounded(&mesh, &link);
        }
    }
}
