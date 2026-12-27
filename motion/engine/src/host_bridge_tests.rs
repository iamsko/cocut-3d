//! The host bridge: a host that shares the project (CoCut's live co-editing) swaps in remote
//! states with [`Session::apply_remote`] and owns Undo/Redo through [`Session::set_external_undo`].

use crate::Session;
use effectcraft_project::{ItemKind, Project};
use std::sync::Arc;

fn with_folder(s: &mut Session, name: &str) {
    s.edit("New Folder", None, |p, _| {
        p.add_item(name, effectcraft_color::Label::Sandstone, None, ItemKind::Folder);
        Ok(())
    })
    .unwrap();
}

#[test]
fn apply_remote_swaps_the_project_without_an_undo_step() {
    let mut s = Session::default();
    with_folder(&mut s, "Mine");
    let steps = s.history.undo.len();
    let rev = s.revision;

    let mut remote: Project = (*s.project).clone();
    remote.add_item("Theirs", effectcraft_color::Label::Red, None, ItemKind::Folder);
    let remote = Arc::new(remote);
    s.apply_remote(remote.clone());

    assert!(Arc::ptr_eq(&s.project, &remote), "the very state given is installed");
    assert!(s.revision > rev, "the UI sees a new revision");
    assert_eq!(s.history.undo.len(), steps, "no Motion undo step is recorded");
    assert!(s.history.redo.is_empty());
    assert!(s.events.iter().any(|e| matches!(e, crate::Event::ProjectChanged { revision } if *revision == s.revision)));

    // The same state again changes nothing.
    let rev = s.revision;
    s.apply_remote(remote);
    assert_eq!(s.revision, rev);
}

#[test]
fn external_undo_hands_undo_and_redo_to_the_host() {
    let mut s = Session::default();
    with_folder(&mut s, "Before");
    s.set_external_undo(true);
    assert!(s.history.undo.is_empty(), "local snapshots are dropped: the host owns history now");
    with_folder(&mut s, "Shared edit");
    let edited = s.project.clone();

    assert!(s.undo(), "undo is accepted");
    assert!(Arc::ptr_eq(&s.project, &edited), "but the project is not swapped locally");
    s.execute("edit.redo", serde_json::json!({})).unwrap();
    s.execute("edit.undo", serde_json::json!({})).unwrap();
    assert!(Arc::ptr_eq(&s.project, &edited));
    assert_eq!(s.take_external_undo_requests(), vec![true, false, true], "true = undo, in order");
    assert!(s.take_external_undo_requests().is_empty(), "drained");

    // Back to local history: requests stop and stale snapshots never come back.
    s.set_external_undo(false);
    assert!(s.history.undo.is_empty() && s.history.redo.is_empty());
    with_folder(&mut s, "Solo");
    assert!(s.undo());
    assert!(Arc::ptr_eq(&s.project, &edited), "local undo works again");
    assert!(s.take_external_undo_requests().is_empty());
}
