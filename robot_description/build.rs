//! Writes the table of the bundled models: each directory of `models/` is one model,
//! named by its model id, holding `<id>.urdf`, `<id>.srdf` and, where it holds collision
//! meshes, a `meshes/` folder. Each collision mesh a model's URDF names is bundled, by its
//! file name, from the one `meshes/` folder that holds a file of that name
//! ([`mesh_sources::mesh_sources`]). The table embeds each model's files and carries the
//! digest of them all, computed here so that a build without the `meshes` feature holds it
//! too.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs};

#[path = "src/collision_meshes.rs"]
mod collision_meshes;
#[path = "src/digest.rs"]
mod digest;
#[path = "src/mesh_sources.rs"]
mod mesh_sources;

use collision_meshes::{collision_mesh_paths, mesh_name};

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let models_dir = Path::new(&manifest_dir).join("models");
    println!("cargo:rerun-if-changed={}", models_dir.display());

    let ids = sorted_names(&models_dir);
    let file_of = |id: &str, extension: &str| models_dir.join(id).join(format!("{id}.{extension}"));
    let meshes_dir_of = |id: &str| models_dir.join(id).join("meshes");
    let urdfs: Vec<String> = ids
        .iter()
        .map(|id| read_text(&file_of(id, "urdf")))
        .collect();
    let robots: Vec<urdf_rs::Robot> = ids
        .iter()
        .zip(&urdfs)
        .map(|(id, urdf)| {
            urdf_rs::read_from_string(urdf).unwrap_or_else(|error| panic!("{id}.urdf: {error}"))
        })
        .collect();
    let named: Vec<(&str, BTreeSet<&str>)> = ids
        .iter()
        .zip(&robots)
        .map(|(id, robot)| {
            let names = collision_mesh_paths(robot).map(mesh_name).collect();
            (id.as_str(), names)
        })
        .collect();
    let held: Vec<(&str, Vec<String>)> = ids
        .iter()
        .filter(|id| meshes_dir_of(id).is_dir())
        .map(|id| (id.as_str(), sorted_names(&meshes_dir_of(id))))
        .collect();
    let folders: Vec<(&str, BTreeSet<&str>)> = held
        .iter()
        .map(|(id, files)| (*id, files.iter().map(String::as_str).collect()))
        .collect();
    let sources =
        mesh_sources::mesh_sources(&named, &folders).unwrap_or_else(|error| panic!("{error}"));

    let mut table = String::from("static MODELS: &[Model] = &[\n");
    for ((id, urdf), meshes) in ids.iter().zip(&urdfs).zip(sources) {
        let meshes: Vec<(&str, PathBuf)> = meshes
            .into_iter()
            .map(|(name, holder)| (name, meshes_dir_of(holder).join(name)))
            .collect();
        let srdf = file_of(id, "srdf");
        let mesh_bytes: Vec<(String, Vec<u8>)> = meshes
            .iter()
            .map(|(name, path)| (name.to_string(), read(path)))
            .collect();
        let digest = digest::digest_of(urdf.as_bytes(), &read(&srdf), &mesh_bytes);

        writeln!(table, "    Model {{").unwrap();
        writeln!(table, "        id: {id:?},").unwrap();
        writeln!(
            table,
            "        directory: {:?},",
            models_dir.join(id).display().to_string()
        )
        .unwrap();
        writeln!(
            table,
            "        urdf: include_str!({:?}),",
            file_of(id, "urdf").display().to_string()
        )
        .unwrap();
        writeln!(
            table,
            "        srdf: include_str!({:?}),",
            srdf.display().to_string()
        )
        .unwrap();
        writeln!(table, "        digest: {digest:?},").unwrap();
        writeln!(table, "        #[cfg(feature = \"meshes\")]").unwrap();
        writeln!(table, "        meshes: &[").unwrap();
        for (name, path) in &meshes {
            let path = path.display().to_string();
            writeln!(table, "            ({name:?}, include_bytes!({path:?})),").unwrap();
        }
        writeln!(table, "        ],").unwrap();
        writeln!(table, "        #[cfg(not(feature = \"meshes\"))]").unwrap();
        writeln!(table, "        meshes: &[],").unwrap();
        writeln!(table, "    }},").unwrap();
    }
    table.push_str("];\n");

    let out_dir = env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    fs::write(Path::new(&out_dir).join("models.rs"), table).expect("the table is written");
}

/// The names of the entries of `dir`, sorted.
fn sorted_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
        .map(|entry| {
            let name = entry.expect("a directory entry").file_name();
            name.into_string().expect("a UTF-8 file name")
        })
        .collect();
    names.sort();
    names
}

fn read(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}
