# Correcting the normalization

The automatic normalization sometimes misses a deep brain structure by a millimetre or two, for
example the subthalamic nucleus of a patient with large ventricles. *Refine normalization* lets you
correct it by hand, as Lead-DBS's *WarpDrive* does (Oxenford et al. 2024). You place pairs of
points: a point of the image and the place where it should land in the template. Each pair has a
radius within which it pulls. The program turns all pairs into one smooth correction that is added
to the normalization; the automatic normalization is kept, so you can always go back to it. What the
step writes is described in [Refine normalization](steps.md#refine-normalization).

## Opening the tab

There are three ways to open the *Refine normalization* tab:

- *Refine normalization* on the *Normalize to template* step card, shown once the subject has a
  normalized scan.
- *Refine…* in the [registration review](review.md) of the normalization, after a run.
- *Refine by hand after Normalize* in the options of the *Normalize to template* step. A run then
  pauses after the normalization of each subject (and after the brain-shift correction, when it is
  on) and opens the tab. Saving the corrections lets the run go on; *Close without changes* leaves
  the normalization as it is and lets the run go on (it asks first when there are unsaved
  corrections); *Stop the run* ends the run there. With the
  review set to *After all subjects* the run does not pause; open the tab from the step card when
  the run has finished. With the review *Off* the run still pauses, because you asked for it.

The tab follows the subject you select in the subject list, as *Refine localization* does. With
unsaved corrections it asks before switching. While a run waits for it, or while a save runs, it
stays on its subject. *Open Refine normalization in separate window* (or `F11`) shows the tab in
its own window, which can be maximised; *Dock to main window* puts it back.

## The view

Three panes show the template in axial, coronal and sagittal slices, with the subject image pulled
through the corrected normalization. On the right:

- *Subject image* chooses which image of the subject is shown; *Reset window / level* restores its
  contrast (`Shift` + left drag changes it).
- *Template* shows the template image (or a backdrop) over the subject image, with its *Opacity*.
- *Atlas outlines* draws the outlines of the structures of the chosen atlas set (DISTAL Minimal by
  default); *Show all* and *Hide all* pick the structures.

Hold `O` with the pointer over a pane to see the automatic normalization without your corrections,
`T` to hide the subject image and `S` to hide the outlines. These quick comparisons are the best
way to judge a correction.

## Tools

Choose a *Tool*, then use the left mouse button in a pane. The *Radius* (1 to 50 mm, keys `+` and
`-`) is drawn as a ring at the pointer and applies to the next correction.

| Tool | What it does |
| --- | --- |
| *Crosshair* | no correction: the left button moves the crosshair |
| *Smudge* | drag to push the subject image along the pointer; the whole path becomes one correction |
| *Draw* | draw a line: *To nearest structure* moves it onto the outline of the nearest visible atlas structure, *From nearest structure* moves that outline onto the line, *To following line* moves it onto a second line you draw next |
| *Point to point* | click a point of the subject image, then the place where it belongs |
| *Shrink / expand* | click a centre: twelve points on the radius ring move inwards (*Shrink*) or outwards (*Expand*) by the *Amount* (5 to 95 % of the radius) |
| *Fixed point* | click a point that must stay where the automatic normalization puts it |

`Esc` or a right click cancels the action in progress. A line shorter than 1 mm is too short; a
*Draw* line with no visible atlas structure in the slice stores nothing.

## The corrections table

Every correction is one row: whether it is included in the fit, its name (unique) and its radius
(1 to 50 mm; the delete button removes it). Selecting a row previews that correction. *Sources*
and *Targets* mark the points of the corrections near each pane's slice (rings and dots). *Undo*
(`Ctrl+Z`) and *Redo* (`Ctrl+Y` or `Ctrl+Shift+Z`) step through every change of the table.

*Advanced* holds the settings of the fit:

- *Stiffness* (default 0.1, 0 to 20): 0 moves every point exactly onto its target, larger values
  give a smoother correction.
- *Field spacing* (default 2 mm, 0.5 to 10 mm): the grid on which the view evaluates the correction.
- *Auto update* (on by default) fits the correction after every change; when it is off, *Calculate*
  fits it.
- *Modifiable corrections*: a new correction also moves the targets of the earlier ones, so they
  follow it.

## Snap

*Snap* fine-tunes the targets with a short automatic registration (one SyN stage, started from
the current corrected normalization after lining up the centres of mass of the two images):

- *Last correction* moves only the targets of the last correction; the registration runs in a box
  around them, at least 30 mm beyond its points.
- *All corrections* moves the targets of every included correction; the registration runs on the
  whole image and takes longer.

*Auto apply* runs Snap after every new correction. *Cancel Snap* stops it and keeps the targets as
they were; *Undo* takes a snap back. If you change a correction while Snap runs, its result is
dropped. Snap runs on the graphics card when the normalization does, otherwise with ANTs. Its
settings follow the SyN stage of the *QuickSyN* preset of SlicerANTs, and it prepares the images
as *WarpDrive* does; compared with *WarpDrive*'s own Snap in 3D Slicer, the
snapped targets agree within 0.11 mm on the graphics card and 0.06 mm with ANTs.

## Saving and going back

- *Save* (`Ctrl+Enter`) applies the corrections to the normalization: the corrected warps replace
  the normal ones, the automatic ones are kept, the normalized scans are warped again, and an
  existing reconstruction is moved with the correction (manual corrections, rolls and reviews are
  kept). The step stays not approved.
- *Save and approve* does the same and approves the normalization.
- *Discard* drops the changes since the last save.
- *Revert to automatic normalization* removes the saved correction and restores the automatic
  normalization (it asks first); the corrections stay in the record, so *Save* applies them again.

A correction that folds the image (turns it inside out somewhere) asks before it is saved; fewer or
wider corrections, or a higher *Stiffness*, avoid folds. Saving adds a paragraph to the
[methods text](methods-text.md). Results that depend on the leads, such as the volume of activated
tissue and the 3D scene, must be computed again.

## Template space and native space

*Frame* switches between *Template space* (the panes show the template, the subject image is pulled
through the normalization) and *Native space* (the panes show the subject's anchor image, the
template is pulled through the inverse normalization; *WarpDrive*'s *Inverse* view). The
corrections are carried to the other frame; the result counts as unsaved until you save it.

## During a run

While a run goes on, the tab only shows the normalization: the tools, the table, *Frame*, *Save* and
*Revert* are off, with the reason shown, except while the run waits for this subject. A run that
computes the normalization (or a step before it) again closes the tab. When the normalization is
computed again later, the saved corrections are applied to the new one, and its registration review
notes that its images include them.

## Keys and mouse

| Keys or mouse | Action |
| --- | --- |
| `1` / `2` / `3` | Single pane: axial / coronal / sagittal |
| `0` | Show all three planes |
| `R` | Reset zoom and pan |
| Hold `S` / `T` / `O` | Hide the atlas outlines / hide the subject image / show the automatic normalization |
| `+` or `=` / `-` | Radius of the next correction larger / smaller |
| Mouse wheel | Step the slice of the pane under the pointer |
| Left click or drag | Use the chosen tool |
| `Esc` or right click | Cancel the action in progress |
| `Ctrl+Z`, `Ctrl+Y` or `Ctrl+Shift+Z` | Undo, redo |
| `Ctrl+Enter` | Save the corrections |
| `Shift` + left drag | Window and level of the subject image |
| Right drag, pinch, `Ctrl` + wheel | Zoom |
| Middle drag, `Alt` + left drag | Pan a zoomed pane |

*Keys and mouse* in the tab shows the same list.

## On the command line and in Lead-DBS

The tab saves its corrections in `warpdrive/sub-<id>_desc-refinement.json`.
`dbsloc norm refine my-study 01` applies that record as *Save* does, and `--revert` goes back to
the automatic normalization. `dbsloc norm export-leaddbs my-study 01` writes the normalization and
its corrections in the files Lead-DBS and its *WarpDrive* read, with copies of the subject's
pre-operative scans under the names Lead-DBS hands *WarpDrive* (the anchor scan and the T2w the
normalization used; when Lead-DBS lists another scan last, such as the T2w after a T1-only
normalization, whose earlier copy the export deletes, *WarpDrive* stops at start and the export
warns), and `dbsloc norm refine` imports a
*WarpDrive* session from Lead-DBS when the subject has no refinement record yet. Details:
[Refine normalization](steps.md#refine-normalization) and [the command line](../cli.md#dbsloc-norm).

Each tool, and six corrections per subject replayed on the ten Lead-Tutor subjects, were compared
with *WarpDrive* in 3D Slicer: the tools place the same points within 0.01 mm, and the template
contact positions agree within 0.04 mm.
