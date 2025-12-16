import json

zp = 10

# Calibration points: start (bottom-left corner) and end (top-right corner)
start = [130, -60, zp]
end = [270, 60, zp]

def generate_pillars_4x4(start, end, z_height):
    """
    Generate 16 pillar coordinates in a 4x4 grid with snake/zigzag pattern.

    Args:
        start: [x, y, z] - bottom-left corner (pillar 1)
        end: [x, y, z] - top-right corner (pillar at row 3, col 3)
        z_height: z coordinate for all pillars

    Returns:
        List of 16 pillar coordinates in sequential snake pattern:
        Row 0: left to right (pillars 1-4)
        Row 1: right to left (pillars 5-8)
        Row 2: left to right (pillars 9-12)
        Row 3: right to left (pillars 13-16)
    """
    # Calculate spacing
    delX = (end[0] - start[0]) / 3  # 4 columns, 3 gaps
    delY = (end[1] - start[1]) / 3  # 4 rows, 3 gaps

    print(f"Calculated spacing: delX = {delX:.2f}, delY = {delY:.2f}")

    pillars = []

    for row in range(4):
        y = start[1] + row * delY

        if row % 2 == 0:
            # Even rows (0, 2): left to right
            for col in range(4):
                x = start[0] + col * delX
                pillars.append([x, y, z_height])
        else:
            # Odd rows (1, 3): right to left
            for col in range(3, -1, -1):
                x = start[0] + col * delX
                pillars.append([x, y, z_height])

    return pillars

# Generate the 16 pillars
grid_pillars = generate_pillars_4x4(start, end, zp)

# Home/starting position (index 0)
home_position = [0, 195.0, 70.0]

# Full pillars list with home position at index 0
# pillars = [home_position] + grid_pillars
pillars = grid_pillars


# Print pillar positions for verification
print("\nGenerated pillar positions:")
for i, p in enumerate(pillars):
    print(f"  Pillar {i}: [{p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}]")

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
