//! The `.workflow` archive: the files of a bundle in one zip file, the bundle
//! document and the workflow at its root, the other files under `files/` and
//! the reports of the trials under `trials/`. An archive whose files all
//! stand in one directory that holds the bundle document reads as the files
//! of that directory.
//!
//! The archive is read in memory, and nothing here writes a file. A read
//! holds the archive, its entries and what they unpack to within
//! [`ArchiveLimits`], and refuses an entry that is a symbolic link, that is
//! no UTF-8 text, or whose path leaves the archive. A written archive holds
//! its files in one order, each deflated and with one fixed time, so it
//! changes only with its files.

use std::io::{Cursor, Read, Write};

use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, DateTime, ZipArchive, ZipWriter};

use crate::bundle::{BUNDLE_PATH, BundleFile, WORKFLOW_PATH, path_refusal, unsafe_path_refusal};
use crate::refusal::{At, Refusal, Refusals};

/// The Unix mode of each file of a written archive.
const FILE_MODE: u32 = 0o644;

/// The most that an archive holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveLimits {
    /// The most bytes of the archive itself.
    pub archive_bytes: usize,
    /// The most bytes that the files of the archive unpack to, together.
    pub unpacked_bytes: usize,
    /// The most entries of the archive, its directories among them.
    pub entries: usize,
}

/// The limits of a `.workflow` archive: 16 MiB, which unpack to at most
/// 64 MiB, in at most 1024 entries.
pub const ARCHIVE_LIMITS: ArchiveLimits = ArchiveLimits {
    archive_bytes: 16 * 1024 * 1024,
    unpacked_bytes: 64 * 1024 * 1024,
    entries: 1024,
};

/// The files of `archive`, each by its path from the root of the bundle,
/// within `limits`.
pub(crate) fn unpack(archive: &[u8], limits: &ArchiveLimits) -> Result<Vec<BundleFile>, Refusals> {
    if archive.len() > limits.archive_bytes {
        return Err(refused(format!(
            "the archive has {} bytes, above the limit of {}",
            archive.len(),
            limits.archive_bytes
        )));
    }
    let mut zip = ZipArchive::new(Cursor::new(archive)).map_err(not_an_archive)?;
    if zip.len() > limits.entries {
        return Err(refused(format!(
            "the archive has {} entries, above the limit of {}",
            zip.len(),
            limits.entries
        )));
    }
    let mut left = limits.unpacked_bytes;
    let mut files = Vec::new();
    let mut refusals = Vec::new();
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index).map_err(not_an_archive)?;
        let Ok(name) = std::str::from_utf8(entry.name_raw()).map(str::to_owned) else {
            refusals.push(Refusal::new(
                At::Document,
                format!("the name of the entry {index} of the archive is no UTF-8 text"),
            ));
            continue;
        };
        if entry.is_symlink() {
            refusals.push(Refusal::new(
                At::field(name),
                "is a symbolic link; an archive holds files alone",
            ));
            continue;
        }
        let is_directory = entry.is_dir();
        let path = match is_directory {
            true => name.strip_suffix('/').unwrap_or(&name),
            false => &name,
        };
        if let Some(reason) = unsafe_path_refusal(path) {
            refusals.push(Refusal::new(At::field(name), reason));
            continue;
        }
        if is_directory {
            continue;
        }
        // An entry says how many bytes it unpacks to, and can say less than
        // it holds: the read stops one byte after the limit.
        let most = u64::try_from(left).unwrap_or(u64::MAX).saturating_add(1);
        let mut bytes = Vec::new();
        if let Err(error) = (&mut entry).take(most).read_to_end(&mut bytes) {
            return Err(Refusals::one(Refusal::new(
                At::field(name),
                format!("does not read: {error}"),
            )));
        }
        if bytes.len() > left {
            return Err(refused(format!(
                "the archive unpacks to more than the limit of {} bytes",
                limits.unpacked_bytes
            )));
        }
        left -= bytes.len();
        match String::from_utf8(bytes) {
            Ok(content) => files.push(BundleFile {
                path: name,
                content,
            }),
            Err(_) => refusals.push(Refusal::new(At::field(name), "is no UTF-8 text")),
        }
    }
    Refusals::or_ok(refusals, ())?;
    Ok(without_top_directory(files))
}

/// `files` without their top-level directory, when the root holds no bundle
/// document and one directory holds every file, the bundle document among
/// them; else `files` as they are.
fn without_top_directory(files: Vec<BundleFile>) -> Vec<BundleFile> {
    if files.iter().any(|file| file.path == BUNDLE_PATH) {
        return files;
    }
    let Some(directory) = files
        .first()
        .and_then(|file| file.path.split_once('/'))
        .map(|(top, _)| format!("{top}/"))
    else {
        return files;
    };
    // The path of each file inside the directory, when it holds every file.
    let inside: Option<Vec<String>> = files
        .iter()
        .map(|file| file.path.strip_prefix(&directory).map(str::to_owned))
        .collect();
    let Some(inside) = inside.filter(|paths| paths.iter().any(|path| path == BUNDLE_PATH)) else {
        return files;
    };
    // Only the path of a file changes: its content moves, with no copy.
    files
        .into_iter()
        .zip(inside)
        .map(|(file, path)| BundleFile {
            path,
            content: file.content,
        })
        .collect()
}

/// The archive of `files`, the files of a bundle, within `limits`: the
/// bundle document, the workflow, then the other files in the order of their
/// paths.
pub(crate) fn pack(files: &[BundleFile], limits: &ArchiveLimits) -> Result<Vec<u8>, Refusals> {
    let mut ordered: Vec<&BundleFile> = files.iter().collect();
    ordered.sort_by_key(|file| (place_of(&file.path), file.path.as_str()));
    let mut refusals: Vec<Refusal> = ordered
        .iter()
        .filter_map(|file| {
            path_refusal(&file.path).map(|reason| Refusal::new(At::field(&file.path), reason))
        })
        .collect();
    refusals.extend(
        ordered
            .windows(2)
            .filter(|pair| pair[0].path == pair[1].path)
            .map(|pair| Refusal::new(At::field(&pair[0].path), "appears twice")),
    );
    Refusals::or_ok(refusals, ())?;
    if ordered.len() > limits.entries {
        return Err(refused(format!(
            "the bundle has {} files, above the limit of {} entries of an archive",
            ordered.len(),
            limits.entries
        )));
    }
    let unpacked: usize = ordered.iter().map(|file| file.content.len()).sum();
    if unpacked > limits.unpacked_bytes {
        return Err(refused(format!(
            "the files of the bundle have {unpacked} bytes, above the limit of {} that an archive unpacks to",
            limits.unpacked_bytes
        )));
    }
    let options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .last_modified_time(DateTime::default())
        .unix_permissions(FILE_MODE);
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    for file in ordered {
        writer
            .start_file(file.path.as_str(), options)
            .map_err(not_written)?;
        writer
            .write_all(file.content.as_bytes())
            .map_err(not_written)?;
    }
    let archive = writer.finish().map_err(not_written)?.into_inner();
    if archive.len() > limits.archive_bytes {
        return Err(refused(format!(
            "the archive of the bundle has {} bytes, above the limit of {}",
            archive.len(),
            limits.archive_bytes
        )));
    }
    Ok(archive)
}

/// Where a file stands in a written archive: the bundle document, the
/// workflow, then each other file.
fn place_of(path: &str) -> u8 {
    match path {
        BUNDLE_PATH => 0,
        WORKFLOW_PATH => 1,
        _ => 2,
    }
}

fn refused(reason: String) -> Refusals {
    Refusals::one(Refusal::new(At::Document, reason))
}

fn not_an_archive(error: impl std::fmt::Display) -> Refusals {
    refused(format!("does not read as a zip archive: {error}"))
}

fn not_written(error: impl std::fmt::Display) -> Refusals {
    refused(format!("the archive of the bundle does not write: {error}"))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::bundle::{Bundle, FILES_DIR};
    use crate::lock::Lock;
    use crate::workflow::Workflow;

    fn a_workflow() -> Workflow {
        let text = serde_json::json!({
            "workflow_schema": "workflow/v1",
            "manifest": { "name": "home", "revision": 1 },
            "task": { "objective": "Go home" },
            "contracts": { "postures": "postures:v1" },
            "roles": { "arm": {} },
            "success": "true",
            "stages": [{
                "id": "home",
                "label": "Move the arm to its home posture",
                "actions": { "arm": { "tree": { "id": "home", "timeout_s": 30, "call": { "member": "postures.move_to_home" } } } },
            }],
        });
        Workflow::parse(&text.to_string()).unwrap()
    }

    fn a_lock() -> Lock {
        Lock {
            contracts: BTreeMap::new(),
            peppy: "v0.40.0".into(),
            nodes: BTreeMap::new(),
        }
    }

    /// The files of a bundle with one world file.
    fn bundle_files() -> Vec<BundleFile> {
        let world = BundleFile {
            path: format!("{FILES_DIR}world.json5"),
            content: "{ world: 1 }".into(),
        };
        Bundle::write(&a_workflow(), vec![world], a_lock()).unwrap()
    }

    /// What a test puts in an archive under a name.
    enum Entry<'a> {
        File(&'a [u8]),
        Directory,
        SymbolicLink(&'a str),
    }

    /// A zip archive with `entries` as they are given: no rule of a bundle
    /// holds for their names.
    fn zip_of(entries: &[(&str, Entry)]) -> Vec<u8> {
        let options = SimpleFileOptions::default().last_modified_time(DateTime::default());
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        for (name, entry) in entries {
            match entry {
                Entry::File(bytes) => {
                    writer.start_file(*name, options).unwrap();
                    writer.write_all(bytes).unwrap();
                }
                Entry::Directory => writer.add_directory(*name, options).unwrap(),
                Entry::SymbolicLink(target) => writer.add_symlink(*name, *target, options).unwrap(),
            }
        }
        writer.finish().unwrap().into_inner()
    }

    /// The archive of the files of a bundle, each under `prefix`, with
    /// `extra` after them.
    fn archive_with(prefix: &str, extra: &[(&str, Entry)]) -> Vec<u8> {
        let files = bundle_files();
        let names: Vec<String> = files
            .iter()
            .map(|file| format!("{prefix}{}", file.path))
            .collect();
        let mut entries: Vec<(&str, Entry)> = names
            .iter()
            .zip(&files)
            .map(|(name, file)| (name.as_str(), Entry::File(file.content.as_bytes())))
            .collect();
        for (name, entry) in extra {
            let entry = match entry {
                Entry::File(bytes) => Entry::File(bytes),
                Entry::Directory => Entry::Directory,
                Entry::SymbolicLink(target) => Entry::SymbolicLink(target),
            };
            entries.push((name, entry));
        }
        zip_of(&entries)
    }

    fn texts(refusals: Refusals) -> Vec<String> {
        refusals.iter().map(Refusal::to_string).collect()
    }

    fn sorted(mut files: Vec<BundleFile>) -> Vec<BundleFile> {
        files.sort_by(|a, b| a.path.cmp(&b.path));
        files
    }

    #[test]
    fn a_written_archive_opens_as_the_bundle_of_its_files() {
        let files = bundle_files();
        let archive = Bundle::write_archive(&files).unwrap();
        assert_eq!(
            sorted(Bundle::files_of_archive(&archive).unwrap()),
            sorted(files.clone())
        );
        assert_eq!(
            Bundle::open_archive(&archive).unwrap(),
            Bundle::open(files).unwrap()
        );
    }

    #[test]
    fn an_archive_changes_only_with_its_files() {
        let files = bundle_files();
        let archive = Bundle::write_archive(&files).unwrap();
        assert_eq!(Bundle::write_archive(&files).unwrap(), archive);
        let reversed: Vec<BundleFile> = files.iter().rev().cloned().collect();
        assert_eq!(Bundle::write_archive(&reversed).unwrap(), archive);
        let mut changed = files;
        changed[2].content.push(' ');
        assert_ne!(Bundle::write_archive(&changed).unwrap(), archive);
    }

    #[test]
    fn an_archive_is_written_from_the_files_of_a_bundle_alone() {
        let mut twice = bundle_files();
        twice.push(twice[2].clone());
        assert_eq!(
            texts(Bundle::write_archive(&twice).unwrap_err()),
            [format!("{FILES_DIR}world.json5: appears twice")]
        );
        let mut stray = bundle_files();
        stray.push(BundleFile {
            path: "../notes.txt".into(),
            content: String::new(),
        });
        assert_eq!(
            texts(Bundle::write_archive(&stray).unwrap_err()),
            ["../notes.txt: is no path inside the bundle directory"]
        );
    }

    #[test]
    fn an_archive_with_one_top_level_directory_reads_as_the_files_of_that_directory() {
        let flat = Bundle::open_archive(&archive_with("", &[])).unwrap();
        let nested = archive_with(
            "home.1/",
            &[
                ("home.1/", Entry::Directory),
                ("home.1/files/", Entry::Directory),
            ],
        );
        assert_eq!(Bundle::open_archive(&nested).unwrap(), flat);
    }

    #[test]
    fn a_directory_is_no_top_level_directory_unless_it_holds_every_file_and_the_bundle_document() {
        let beside = archive_with("home.1/", &[("notes/readme.txt", Entry::File(b"notes"))]);
        assert_eq!(
            texts(Bundle::open_archive(&beside).unwrap_err()),
            [
                "home.1/bundle.json5: is no file of a bundle: `bundle.json5`, `workflow.json5`, a file of `files/` or a report of `trials/`",
                "home.1/workflow.json5: is no file of a bundle: `bundle.json5`, `workflow.json5`, a file of `files/` or a report of `trials/`",
                "home.1/files/world.json5: is no file of a bundle: `bundle.json5`, `workflow.json5`, a file of `files/` or a report of `trials/`",
                "notes/readme.txt: is no file of a bundle: `bundle.json5`, `workflow.json5`, a file of `files/` or a report of `trials/`",
            ]
        );
        let without_document = zip_of(&[("files/world.json5", Entry::File(b"{ world: 1 }"))]);
        assert_eq!(
            texts(Bundle::open_archive(&without_document).unwrap_err()),
            ["bundle.json5: is missing from the bundle"]
        );
        let two_levels = archive_with("exports/home.1/", &[]);
        assert!(Bundle::open_archive(&two_levels).is_err());
    }

    #[test]
    fn an_entry_whose_path_leaves_the_archive_is_refused() {
        for (name, reason) in [
            ("../evil.json5", "is no path inside the bundle directory"),
            (
                "files/../../evil.json5",
                "is no path inside the bundle directory",
            ),
            (
                "files/./world2.json5",
                "is no path inside the bundle directory",
            ),
            ("/etc/passwd", "is no relative path written with `/`"),
            ("files\\evil.json5", "is no relative path written with `/`"),
            ("files/evil\u{0}.json5", "holds a control character"),
        ] {
            let archive = archive_with("", &[(name, Entry::File(b"{}"))]);
            assert_eq!(
                texts(Bundle::open_archive(&archive).unwrap_err()),
                [format!("{name}: {reason}")],
                "{name:?}"
            );
        }
        let directory = archive_with("", &[("../evil/", Entry::Directory)]);
        assert_eq!(
            texts(Bundle::open_archive(&directory).unwrap_err()),
            ["../evil/: is no path inside the bundle directory"]
        );
    }

    #[test]
    fn a_symbolic_link_is_refused() {
        let archive = archive_with(
            "",
            &[("files/link.json5", Entry::SymbolicLink("/etc/passwd"))],
        );
        assert_eq!(
            texts(Bundle::open_archive(&archive).unwrap_err()),
            ["files/link.json5: is a symbolic link; an archive holds files alone"]
        );
    }

    #[test]
    fn an_entry_that_is_no_utf8_text_is_refused_by_its_name_or_its_content() {
        let content = archive_with("", &[("files/picture.json5", Entry::File(&[0xff, 0xfe]))]);
        assert_eq!(
            texts(Bundle::open_archive(&content).unwrap_err()),
            ["files/picture.json5: is no UTF-8 text"]
        );
        // The name of an entry stands in its local header and in the central
        // directory, and no checksum covers it.
        let mut name = archive_with("", &[("files/QQ.json5", Entry::File(b"{}"))]);
        let places: Vec<usize> = name
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair == b"QQ")
            .map(|(place, _)| place)
            .collect();
        assert_eq!(places.len(), 2);
        for place in places {
            name[place..place + 2].copy_from_slice(&[0xff, 0xfe]);
        }
        assert_eq!(
            texts(Bundle::open_archive(&name).unwrap_err()),
            ["the name of the entry 3 of the archive is no UTF-8 text"]
        );
    }

    #[test]
    fn an_archive_above_a_limit_is_refused() {
        let archive = archive_with("", &[]);
        let unpacked: usize = bundle_files().iter().map(|file| file.content.len()).sum();
        let exact = ArchiveLimits {
            archive_bytes: archive.len(),
            unpacked_bytes: unpacked,
            entries: 3,
        };
        assert_eq!(unpack(&archive, &exact).unwrap().len(), 3);
        for (limits, reason) in [
            (
                ArchiveLimits {
                    archive_bytes: archive.len() - 1,
                    ..exact
                },
                format!(
                    "the archive has {} bytes, above the limit of {}",
                    archive.len(),
                    archive.len() - 1
                ),
            ),
            (
                ArchiveLimits {
                    unpacked_bytes: unpacked - 1,
                    ..exact
                },
                format!(
                    "the archive unpacks to more than the limit of {} bytes",
                    unpacked - 1
                ),
            ),
            (
                ArchiveLimits {
                    entries: 2,
                    ..exact
                },
                "the archive has 3 entries, above the limit of 2".to_owned(),
            ),
        ] {
            assert_eq!(texts(unpack(&archive, &limits).unwrap_err()), [reason]);
        }
    }

    #[test]
    fn a_bundle_above_a_limit_writes_no_archive() {
        let files = bundle_files();
        let unpacked: usize = files.iter().map(|file| file.content.len()).sum();
        let archive = pack(&files, &ARCHIVE_LIMITS).unwrap();
        let exact = ArchiveLimits {
            archive_bytes: archive.len(),
            unpacked_bytes: unpacked,
            entries: 3,
        };
        assert_eq!(pack(&files, &exact).unwrap(), archive);
        for (limits, part) in [
            (
                ArchiveLimits {
                    archive_bytes: archive.len() - 1,
                    ..exact
                },
                "the archive of the bundle has",
            ),
            (
                ArchiveLimits {
                    unpacked_bytes: unpacked - 1,
                    ..exact
                },
                "the files of the bundle have",
            ),
            (
                ArchiveLimits {
                    entries: 2,
                    ..exact
                },
                "the bundle has 3 files",
            ),
        ] {
            let refused = texts(pack(&files, &limits).unwrap_err());
            assert!(
                refused.len() == 1 && refused[0].contains(part),
                "{refused:?}"
            );
        }
    }

    #[test]
    fn bytes_that_are_no_zip_archive_are_refused() {
        let refused =
            texts(Bundle::open_archive(b"{ workflow_schema: \"workflow/v1\" }").unwrap_err());
        assert!(
            refused.len() == 1 && refused[0].starts_with("does not read as a zip archive: "),
            "{refused:?}"
        );
    }
}
