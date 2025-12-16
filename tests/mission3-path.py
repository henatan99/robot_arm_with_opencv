import json

zp = 10

pillars = [
    [
      -2.449293598294706e-15,
      195.0,
      70.0
    ],
    [130, -60, zp],
    [176.7, -60, zp],
    [223.3, -60, zp],
    [270, -60, zp],
    [270, -20, zp],
    [223.3, -20, zp],
    [176.7, -20, zp],
    [130, -20, zp],
    [130, 20, zp],
    [176.7, 20, zp],
    [223.3, 20, zp],
    [270, 20, zp],
    [270, 60, zp],
    [223.3, 60, zp],
    [176.7, 60, zp],
    [130, 60, zp]
]

picked = [8, 7, 6, 11, 13]

mid = pillars[picked[0]]
mid[2] = mid[2] + 70 

waypoints = [pillars[0], mid] + [pillars[i] for i in picked]

dh_parameters = [
    [0, 30, 0, -90],
    [-90, 0, 160, 0],
    [90, 0, 140, 0],
    [90, 0, 120, 0],
    [-90, 0, 55, 0]
]

output = {
    "waypoints": waypoints,
    "dh_parameters": dh_parameters
}

with open("tests/pillars.json", "w") as f:
    json.dump(output, f, indent=2)

print("Created tests/pillars.json")
