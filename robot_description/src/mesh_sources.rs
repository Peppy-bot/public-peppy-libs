//! Where the build bundles each model's collision meshes from: each mesh the model's URDF
//! names, by its file name, comes from the one `meshes/` folder of `models/` that holds a
//! file of that name, so models that name one mesh read one file. The build script and
//! this crate's tests share this module.

use std::collections::{BTreeMap, BTreeSet};

/// A mesh name that no one folder gives, or a file of a folder that no model names.
#[derive(Debug, PartialEq, thiserror::Error)]
pub(crate) enum MeshSourceError {
    #[error(
        "the URDF of {model} names the collision mesh {name:?}, and no models/*/meshes/ \
         folder holds a file of that name: put the file in models/{model}/meshes/"
    )]
    Unheld { model: String, name: String },
    #[error(
        "{} are files of one name, and a model's URDF names a collision mesh by its file name \
         alone: keep one of them, which every model that names {name} reads", files(name, .holders)
    )]
    HeldTwice { name: String, holders: Vec<String> },
    #[error(
        "models/{holder}/meshes/{name} is a file that no model's URDF names as a collision \
         mesh: remove it"
    )]
    Unnamed { holder: String, name: String },
}

/// The file `name` of the `meshes/` folder of each model of `holders`, as a refusal writes
/// them: "models/arm/meshes/link.stl and models/platform/meshes/link.stl".
fn files(name: &str, holders: &[String]) -> String {
    let files: Vec<String> = holders
        .iter()
        .map(|holder| format!("models/{holder}/meshes/{name}"))
        .collect();
    files.join(" and ")
}

/// The folder of each collision mesh of each of `models`: for each model, its id and the
/// file names of the collision meshes its URDF names; for each of `folders`, the id of the
/// model whose `meshes/` folder it is and the names of the files it holds. Gives each
/// model's meshes, in the order of `models`, each by its name with the id of the model
/// whose folder holds it, in the order of the names. A name that no folder holds or that
/// two folders hold, and a file that no model names, are refused.
pub(crate) fn mesh_sources<'a>(
    models: &[(&'a str, BTreeSet<&'a str>)],
    folders: &[(&'a str, BTreeSet<&'a str>)],
) -> Result<Vec<Vec<(&'a str, &'a str)>>, MeshSourceError> {
    let holders: BTreeMap<&str, Vec<&str>> =
        folders
            .iter()
            .fold(BTreeMap::new(), |mut holders, (holder, files)| {
                for &file in files {
                    holders.entry(file).or_insert_with(Vec::new).push(*holder);
                }
                holders
            });
    let holder_of: BTreeMap<&str, &str> = holders
        .into_iter()
        .map(|(name, holders)| match holders.as_slice() {
            [holder] => Ok((name, *holder)),
            _ => Err(MeshSourceError::HeldTwice {
                name: name.to_string(),
                holders: holders.iter().map(|holder| holder.to_string()).collect(),
            }),
        })
        .collect::<Result<_, _>>()?;
    let named: BTreeSet<&str> = models
        .iter()
        .flat_map(|(_, names)| names)
        .copied()
        .collect();
    if let Some((name, holder)) = holder_of.iter().find(|(name, _)| !named.contains(*name)) {
        return Err(MeshSourceError::Unnamed {
            holder: holder.to_string(),
            name: name.to_string(),
        });
    }
    models
        .iter()
        .map(|(model, names)| {
            names
                .iter()
                .map(|&name| {
                    let holder = holder_of.get(name).ok_or_else(|| MeshSourceError::Unheld {
                        model: model.to_string(),
                        name: name.to_string(),
                    })?;
                    Ok((name, *holder))
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set<'a>(names: &[&'a str]) -> BTreeSet<&'a str> {
        names.iter().copied().collect()
    }

    // Each model reads each mesh it names from the one folder that holds it, its own or
    // another model's, and a model of no mesh reads none.
    #[test]
    fn each_mesh_comes_from_the_one_folder_that_holds_it() {
        let models = [
            ("arm", set(&["link.stl", "torso.stl"])),
            ("base", set(&[])),
            ("platform", set(&["link.stl", "lift.stl"])),
        ];
        let folders = [
            ("arm", set(&["link.stl", "torso.stl"])),
            ("platform", set(&["lift.stl"])),
        ];
        assert_eq!(
            mesh_sources(&models, &folders),
            Ok(vec![
                vec![("link.stl", "arm"), ("torso.stl", "arm")],
                vec![],
                vec![("lift.stl", "platform"), ("link.stl", "arm")],
            ])
        );
    }

    // Two files of one name, a name that no folder holds and a file that no model names are
    // each refused, naming both files, the model or the file.
    #[test]
    fn a_mesh_of_no_one_folder_and_a_file_no_model_names_are_refused() {
        let models = [
            ("arm", set(&["link.stl"])),
            ("platform", set(&["link.stl"])),
        ];
        let twice = mesh_sources(
            &models,
            &[
                ("arm", set(&["link.stl"])),
                ("platform", set(&["link.stl"])),
            ],
        )
        .expect_err("two folders hold link.stl");
        assert_eq!(
            twice.to_string(),
            "models/arm/meshes/link.stl and models/platform/meshes/link.stl are files of one \
             name, and a model's URDF names a collision mesh by its file name alone: keep one \
             of them, which every model that names link.stl reads"
        );
        assert_eq!(
            mesh_sources(&models, &[])
                .expect_err("no folder holds link.stl")
                .to_string(),
            "the URDF of arm names the collision mesh \"link.stl\", and no models/*/meshes/ \
             folder holds a file of that name: put the file in models/arm/meshes/"
        );
        assert_eq!(
            mesh_sources(&models, &[("arm", set(&["link.stl", "spare.stl"]))])
                .expect_err("no model names spare.stl")
                .to_string(),
            "models/arm/meshes/spare.stl is a file that no model's URDF names as a collision \
             mesh: remove it"
        );
    }
}
