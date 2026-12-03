# Orders

An order is one job: a customer's gear set, what it has to do, and where the reducer goes on the customer's machine. `<order>.json` holds what our duty sheet holds, as data. Lengths are in millimetres, forces in newtons.

## Axes

Both shafts run along z. The pinion shaft's axis passes through x = 0, y = 0, the gear shaft's axis through x = the centre distance, y = 0. z = 0 is the middle of the gears' face width. The unit stands on its feet on the machine's base plate: down is -y.

## The fields

- `gear_set`: spur gears, the module, the pressure angle, the two tooth counts, the centre distance and the face width.
- `duty`: the pinion shaft drives, with `input_torque_nm` at `input_speed_rpm`, anticlockwise for an observer on the +z side looking back at the origin (the rotation vector points along +z). The gear shaft's speed is the input speed times the pinion's tooth count over the gear's. `required_bearing_life_h` is the life of DG-07 2.2 and `wall_between_bearing_seats_mm` the wall of DG-07 2.7.
- `pinion_shaft`, `gear_shaft`: where the axis is (`axis_x_mm`), the speed, and the shaft as bought: the journals, one on each side of the gear, have `journal_diameter_mm` and are `journal_length_mm` long; each runs outwards from a shoulder of `shoulder_diameter_mm` at `shoulders_z_mm` (the first below the gear, the second above). Beyond one journal the shaft goes on at `extension_diameter_mm` to `end_z_mm`; that is the end that leaves the unit. A bearing may be no wider than the journal is long.
- `belt_pull` (pinion shaft) and `chain_pull` (gear shaft): a steady force on the shaft's extension, with the z at which it acts. The pulley and the sprocket are fitted by the customer, are not in the model, and are taken off before a seal is changed.
- `installation`: the top face of the base plate is the plane y = `base_top_y_mm`. The unit is held down by four socket head cap screws of size `foot_screw` into the tapped holes of the base, whose axes run along y through the (x, z) pairs of `tapped_holes_xz_mm`. The screws are fitted by the customer and are not in the model. `guard_plate_mm` gives the extent of the guard plate that stands on the base; it is in the model of the machine part. `space_mm` is the space left on the machine for the unit, from `low` to `high`: only the two shafts pass beyond it. The unit is lifted into place by hand: the custom parts together weigh at most `max_mass_kg`, taken as aluminium of `density_kg_m3`.
- `oil_space_points_mm`: points in the oil space, for the reviewer. Each lies 0.5 mm from a turning gear, inside the running clearance, so it is in the oil space of any model that meets DG-07 4.3.

## Forces on the shafts, steady, all of them

- The tooth force, at the pitch point on the line between the two axes, at z = 0. It has a tangential part, the input torque over the pinion's pitch radius, and a radial part, the tangential part times the tangent of the pressure angle, pushing the two shafts apart. Work out its directions from the sense of rotation.
- The belt pull on the pinion shaft and the chain pull on the gear shaft, as the order gives them.

## The range

Every order is drawn as follows, and the orders your program is judged on are drawn in the same way.

| | |
|---|---|
| Module | 1.5, 2 or 2.5; pressure angle 20 degrees; face width 10 modules |
| Teeth | pinion 17 to 23; gear 2.2 to 3.4 times as many |
| Input | 8 to 40 N m at 950, 1450 or 2900 rev/min |
| Required bearing life | 12000 to 25000 h |
| Wall between bearing seats | 4, 5 or 6 mm |
| Journal diameters, pinion and gear | 15 and 20, 17 and 25, 20 and 25, 20 and 30, 25 and 30, or 25 and 35 |
| Journals | 15 to 21 mm long; the shoulder below the gear 22 to 34 mm from z = 0, the one above up to 9 mm further out; the extension 5 mm smaller than the journal |
| Belt pull | 0.6 to 1.6 times the tangential tooth force, in any direction square to the shaft, on the -z side, 28 to 46 mm further from z = 0 than the lower shoulder; the shaft ends 15 mm beyond it |
| Chain pull | 0.8 to 2.0 times the tangential tooth force, in any direction square to the shaft, on the +z side, 28 to 46 mm further from z = 0 than the lower shoulder is; the shaft ends 15 mm beyond it |

The installation follows the gear set. Call the clear half width of a shaft the larger of its gear's tip radius plus 3 mm and the half diameter of the largest catalogue bearing for its journal plus 2 mm.

| | |
|---|---|
| Tapped holes | a rectangle of four: one pair 14 to 30 mm beyond the pinion's clear half width on the -x side, the other 14 to 30 mm beyond the gear's on the +x side (drawn separately); the rows 8 to 14 mm either side of z = 0 (each drawn separately) |
| Base plate | its top face 6 to 20 mm below the gear's tip circle |
| Space | in x, 12 to 18 mm beyond the holes each way; in y, from the base to 6 to 30 mm above the gear's tip circle; in z, 16 to 22 mm beyond the outer ends of the journals each way |
| Guard plate | 8 mm thick, square to z, standing on the base, 4 to 20 mm beyond the space on the +z side; from 14 to 30 mm inside the +x holes, but never inside the gear's clear half width, to 20 mm outside them; 25 to 80 mm high |
| Mass | at most 15 kg |

Drawn lengths of the installation are whole millimetres. A draw the catalogue cannot serve is not an order: for every order at least one choice of four bearings meets DG-07 2.2 and 2.7, there is a seal for each extension, and each shaft's shoulder is as large as the largest bearing for its journal needs.
