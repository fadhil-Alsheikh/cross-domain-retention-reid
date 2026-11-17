# Identity and camera namespaces

## Single-dataset training
* **VeRi-776.** Training identities and cameras are read from `train_label.xml` (37,746 entries in the official file; the copy used for training loads 37,745). Vehicle IDs are relabelled to contiguous classes 0..574 in sorted order. Camera IDs keep their numbers (c001 → 1), so the camera table has 21 slots (0..20). Query and gallery keep the original vehicle IDs.
* **CityFlow (derived).** File names follow `PPPPPP_sSS_CCC_FFFFFF.jpg` = identity, scene, camera, frame. Training identities 000000..000489 are relabelled to 0..489; cameras keep their numbers (41 slots, 40 used); scenes keep their numbers (6 slots, 5 used: S01-S05). Test identities start at 100000 and are never relabelled.
* **Market-1501.** Standard file names; junk identity −1 removed from the gallery under the official protocol.

## Joint training (Table 5)
CityFlow training identities are shifted above VeRi (class = CityFlow class + 575, 1,065 classes in total), and CityFlow cameras are shifted by the size of the VeRi camera table (camera + 21). A dataset flag (0 = VeRi, 1 = CityFlow) is attached to every sample. The scene embedding is disabled in joint runs.

## Cross-dataset evaluation
On the target, the camera embedding is switched off (`cam_scale = 0`) and camera indices are clamped to the source table only to keep the lookup valid; with `cam_scale = 0` the clamped index has no effect. The scene embedding is not applied on the target.
