# heph_v1 mounts  How each heph_v1 part bolts to its neighbours
# all coords in that part's own spec frame (mm), same frame as its STL. [M] = guess, check before cutting metal.

## Layout
Body = 2 printed hip modules (front + rear, rear is the same part turned 180 about z) in a carbon tub: floor panel + 2 side panels, lid on top comes off.
Battery (300 x 76 x 32) and electronics sit between the modules, wiring runs through the cable bores in the module flanges.
Mirror pairs: ab/ad link FL = RR turned 180 about z, FR = RL = mirror. Thigh and shank are the same left and right (z symmetric shank, thigh mirror for the other side [M]).

## hip_module
- x 0 = inboard face (battery side), 96 = end face. y 0..240 body width, centre line y 120. z 0 floor, 120 lid
- ab/ad actuators along x at (y 60, z 60) and (y 180, z 60)
- actuator back flange: solid ring r 30..42 at x 6..18, bolt circle ~r 36 [M]. stator + ab/ad torque go in here
- actuator nose: support ring r 46.6..54 at x 87..96, bearing seat for the output side (radial load only)
- cable bore r 30 through each flange (x 0..18) into the battery bay
- floor panel bolts on the z = 0 face along two 24 wide bands (y 0..24, y 216..240), full length x 0..96
- side panels bolt on the y = 0 and y = 240 faces, two 24 tall bands each (z 0..24, z 96..120), full length
- lid: nothing structural, bolt it to the side panels / module top however is easiest

## abad_link
- x along the body away from the module (ab/ad face at 0, hip axis at 62), y outboard (ab/ad axis at 42), z up (both axes at 54)
- bolts on the ab/ad actuator output: ring r 30..42 on the x = 0 face, centre (0, 42, 54), cable bore r 30 through it
- knee actuator: back face bolts to the ring r 30..45 at y 36..42, centre (62, 39, 54), cable bore r 30
- hip actuator nose: collar r 46..54 at y 180..192, centre (62, 186, 54). mid collar r 46..54 at y 114..120 where the two actuators meet
- actuator stack on the hip axis: knee actuator y 42..117, hip actuator y 117..192. thigh bolts on the hip output at y 192

## thigh
- x along the thigh (hip axis 45, knee axis 495), y fore-aft (both axes at y 57), z joint axis (z_max = actuator side)
- hip: flange ring r 30..42 on the z = 48 face, centre (45, 57), bolts to the hip actuator output (~70 bolt circle [M])
- r 12.5 hole on the hip axis for the knee drive shaft coming through the hollow hip actuator
- knee: r 10 bore (printed r 8.7, bore it out), bearing seats r 18 on the outer 6 of each cheek (z 0..6, 42..48)
- slot between the cheeks z 12..36: hip pulley r 35, knee pulley r 49.7 (1.42x) and the belt all fit inside the hull keep-out (thigh_belt_envelope.stl, 5 mm hip / 5 mm knee clearance on the pulley + belt)
- knee end slot x 450..552 is open full height for the shank hub to swing

## shank
- x knee (axis at 20) toward the foot, y fore-aft (centre 24), z knee axis (0..24)
- knee: r 10 bore through the full 24 width, solid seat r 16 around it, sits on the knee axle between the thigh cheeks
- foot end: socket r 8 bore, wall r 12, x 216..276, the spring section tube plugs in here (bond or cross-pin [M])
