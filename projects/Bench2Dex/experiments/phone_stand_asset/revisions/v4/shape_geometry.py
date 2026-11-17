"""Photo-guided mesh geometry with explicit, separate collision compounds."""
import math
import numpy as np
import trimesh


def rounded_outline(vertices, radius, samples=7):
    vertices = np.asarray(vertices, dtype=float)
    outline = []
    for i, vertex in enumerate(vertices):
        before = vertices[i - 1] - vertex
        after = vertices[(i + 1) % len(vertices)] - vertex
        distance = min(radius, np.linalg.norm(before) * .4, np.linalg.norm(after) * .4)
        start = vertex + before / np.linalg.norm(before) * distance
        end = vertex + after / np.linalg.norm(after) * distance
        for t in np.linspace(0, 1, samples, endpoint=False):
            outline.append((1-t)**2 * start + 2*(1-t)*t*vertex + t*t*end)
    return np.asarray(outline)


def rectangle(length, width, radius):
    return rounded_outline([[-length/2, -width/2], [length/2, -width/2],
                            [length/2, width/2], [-length/2, width/2]], radius)


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def triangulate(outline):
    """Ear clipping for a simple, counterclockwise planar polygon."""
    polygon = np.asarray(outline)
    indices = list(range(len(polygon)))
    faces = []
    while len(indices) > 3:
        found = False
        for i, current in enumerate(indices):
            previous = indices[i-1]
            following = indices[(i+1) % len(indices)]
            a, b, c = polygon[[previous, current, following]]
            if cross(a, b, c) <= 1e-14:
                continue
            blocked = False
            for candidate in indices:
                if candidate in (previous, current, following):
                    continue
                p = polygon[candidate]
                if min(cross(a,b,p), cross(b,c,p), cross(c,a,p)) >= -1e-14:
                    blocked = True
                    break
            if not blocked:
                faces.append([previous, current, following])
                indices.pop(i)
                found = True
                break
        if not found:
            raise ValueError("Outline is self-intersecting or contains degenerate vertices")
    faces.append(indices)
    return np.asarray(faces)


def extrude(outline, thickness):
    count = len(outline)
    vertices = np.vstack([np.column_stack([outline, np.full(count, -thickness/2)]),
                          np.column_stack([outline, np.full(count, thickness/2)])])
    top = triangulate(outline)
    faces = [list(reversed(face)) for face in top]
    faces.extend((top + count).tolist())
    for i in range(count):
        j = (i+1) % count
        faces.extend([[i, j, j+count], [i, j+count, i+count]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("Extruded solid must have a closed outward surface")
    return mesh


def beveled_plate(outline, thickness, bevel):
    """Bevel a simple outline while preserving its outer plan-view dimensions."""
    bevel = min(bevel, thickness*.2)
    inner = []
    for i, vertex in enumerate(outline):
        before = vertex-outline[i-1]
        after = outline[(i+1)%len(outline)]-vertex
        before /= np.linalg.norm(before)
        after /= np.linalg.norm(after)
        n0 = np.array([-before[1],before[0]])
        n1 = np.array([-after[1],after[0]])
        offset = (n0+n1)*bevel/(1+np.dot(n0,n1))
        inner.append(vertex+offset)
    inner = np.asarray(inner)
    rings = [(inner,-thickness/2),(outline,-thickness/2+bevel),
             (outline,thickness/2-bevel),(inner,thickness/2)]
    count = len(outline)
    vertices = np.vstack([np.column_stack([ring,np.full(count,z)]) for ring,z in rings])
    cap = triangulate(inner)
    faces = [list(reversed(face)) for face in cap]
    faces.extend((cap+3*count).tolist())
    for layer in range(3):
        for i in range(count):
            j = (i+1)%count
            a,b = layer*count+i,layer*count+j
            faces.extend([[a,b,b+count],[a,b+count,a+count]])
    mesh = trimesh.Trimesh(vertices=vertices,faces=faces,process=True)
    if not mesh.is_watertight or mesh.volume<=0:
        raise ValueError("Beveled plate is not a closed solid")
    return mesh


def rim_mesh(outer, inner, thickness):
    """Closed rim between matching outlines; leaves the inset pad exposed."""
    n = len(outer)
    vertices = np.vstack([np.column_stack([ring,np.full(n,z)])
        for z in [-thickness/2,thickness/2] for ring in [outer,inner]])
    faces=[]
    for i in range(n):
        j=(i+1)%n
        for a,b,c,d in [(i,j,2*n+j,2*n+i),
                        (n+j,n+i,3*n+i,3*n+j),
                        (j,i,n+i,n+j),
                        (2*n+i,2*n+j,3*n+j,3*n+i)]:
            faces.extend([[a,b,c],[a,c,d]])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=True)
    if not mesh.is_watertight or mesh.volume<=0:
        raise ValueError("Pad rim must be a closed solid")
    return mesh


def plate(length, width, thickness, radius):
    return extrude(rectangle(length, width, radius), thickness)


def along_x(length, width, thickness, radius):
    mesh = plate(thickness, width, length, radius)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2, [0,1,0]))
    return mesh


def in_xz(outline, width):
    mesh = extrude(outline, width)
    matrix = np.eye(4)
    matrix[:3,:3] = [[1,0,0], [0,0,1], [0,1,0]]
    mesh.apply_transform(matrix)
    return mesh


def contains(point, outline):
    x, y = point
    inside = False
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        if (a[1] > y) != (b[1] > y):
            intercept = (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]
            if x < intercept:
                inside = not inside
    return inside


def diamond_relief(outline, pitch, relief, z):
    """One visual mesh of shallow diamond cells, clipped to the pad footprint."""
    vertices, faces = [], []
    low, high = np.min(outline, axis=0), np.max(outline, axis=0)
    radius = pitch * .45
    for row, x in enumerate(np.arange(low[0], high[0], pitch/2)):
        for y in np.arange(low[1] + (row % 2)*pitch/2, high[1], pitch):
            corners = np.array([[x-radius,y], [x,y-radius], [x+radius,y], [x,y+radius]])
            if not all(contains(corner, outline) for corner in corners):
                continue
            index = len(vertices)
            vertices.extend([[cx,cy,z] for cx,cy in corners])
            vertices.append([x,y,z+relief])
            faces.extend([[index+i,index+(i+1)%4,index+4] for i in range(4)])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def hook_profile(projection, lip, radius, thickness):
    """A continuous open J cross-section in the X/Z plane."""
    radius = min(radius, projection*.35)
    points = [[0,0], [0,projection-radius]]
    for angle in np.linspace(0, math.pi/2, 12)[1:]:
        points.append([-radius+radius*math.cos(angle),
                       projection-radius+radius*math.sin(angle)])
    points.append([-max(lip,radius+.001), projection])
    points = np.asarray(points)
    tangent = np.gradient(points, axis=0)
    normals = np.column_stack([-tangent[:,1], tangent[:,0]])
    normals /= np.linalg.norm(normals, axis=1)[:,None]
    outline = np.vstack([points + normals*thickness/2,
                         (points - normals*thickness/2)[::-1]])
    area = np.sum(outline[:,0]*np.roll(outline[:,1],-1) -
                  np.roll(outline[:,0],-1)*outline[:,1])
    if area < 0:
        outline = outline[::-1]
    return outline


def geometry(design):
    dims, p = design["dimensions_m"], design["parameters"]
    bl, bw, bt = dims["base"]
    tl, tw, tt = dims["tray"]
    length = dims["axis_distance"]
    pieces = {name: [] for name in ("base", "arm", "tray")}

    def add(part, name, mesh, center, material="white", collision=True, visual=True):
        mesh.apply_translation(center)
        pieces[part].append({"name":name, "mesh":mesh, "material":material,
                             "collision":collision, "visual":visual})

    def box(part, name, size, center, material="white", collision=True, visual=True):
        add(part, name, trimesh.creation.box(size), center, material, collision, visual)

    def cylinder(part, name, radius, width, center, material="white", collision=False):
        mesh = trimesh.creation.cylinder(radius=radius, height=width, sections=48)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2,[1,0,0]))
        add(part, name, mesh, center, material, collision)

    add("base","rounded_shell",beveled_plate(rectangle(bl,bw,p["base_corner_radius"]),
        bt,p["tray_edge_bevel"]),[bl/2,0,bt/2])
    pivot = np.array([p["pivot_x"],0,dims["lower_pivot_height"]])
    radius = p["hinge_radius"]
    for side in [-1,1]:
        y = side*(p["lower_hinge_width"]/2-.004)
        profile = [[pivot[0]-radius,bt],[pivot[0]+radius,bt],
                   [pivot[0]+radius,pivot[2]]]
        profile += [[pivot[0]+radius*math.cos(a),pivot[2]+radius*math.sin(a)]
                    for a in np.linspace(0,math.pi,18)[1:]]
        add("base",f"round_hinge_cheek_{side}",in_xz(np.array(profile),.008),[0,y,0])
        cylinder("base",f"lower_pin_cap_{side}",p["hinge_endcap_radius"],
                 p["hinge_endcap_thickness"],
                 [pivot[0],side*(p["lower_hinge_width"]/2-p["hinge_endcap_thickness"]/2),pivot[2]])
    sleeve_l = length*p["sleeve_fraction"]
    add("arm","rounded_sleeve",along_x(sleeve_l,p["arm_width"],p["arm_thickness"],
        p["arm_corner_radius"]),[sleeve_l/2,0,0])
    add("arm","telescoping_inner",along_x(length-sleeve_l+.008,p["inner_width"],
        p["inner_thickness"],p["inner_corner_radius"]),
        [(sleeve_l+length)/2-.004,0,0],"inner")
    add("arm","sleeve_collar",along_x(p["sleeve_collar_length"],
        p["arm_width"]+2*p["collar_overhang"],
        p["arm_thickness"]+2*p["collar_overhang"],p["arm_corner_radius"]),
        [sleeve_l-p["sleeve_collar_length"]/2,0,0])
    cylinder("arm","lower_knuckle",radius,p["lower_hinge_width"]-.016-.0006,[0,0,0],
             collision=True)
    add("arm","upper_socket",along_x(.018,p["arm_width"],p["arm_thickness"],
        p["arm_corner_radius"]),[length-.009,0,0])
    cylinder("arm","upper_barrel",p["upper_hinge_radius"],
        p["arm_width"]-.001,[length,0,0],
        collision=True)
    top = -p["tray_hinge_from_top"]
    bottom = top+tl
    shoulder = bottom-p["tray_neck_length"]
    neck_w = p["tray_neck_width"]
    offset = p["tray_hinge_offset"]
    outline = rounded_outline([[top,-tw/2],[shoulder,-tw/2],
        [shoulder,-neck_w/2],[bottom,-neck_w/2],
        [bottom,neck_w/2],[shoulder,neck_w/2],
        [shoulder,tw/2],[top,tw/2]],p["tray_corner_radius"])
    pad_depth = p["pad_thickness"]+p["pad_relief"]
    add("tray","continuous_t_shell",beveled_plate(outline,tt-pad_depth,p["tray_edge_bevel"]),
        [0,0,offset-pad_depth/2],collision=False)
    box("tray","wide_pad_collision",[shoulder-top,tw,tt],
        [(top+shoulder)/2,0,offset],visual=False)
    box("tray","neck_collision",[bottom-shoulder,neck_w,tt],
        [(shoulder+bottom)/2,0,offset],visual=False)
    inset = p["pad_inset"]
    pad_outline = rounded_outline([[top+inset,-tw/2+inset],
        [shoulder-inset,-tw/2+inset],[shoulder-inset,-neck_w/2+inset],
        [bottom-inset,-neck_w/2+inset],[bottom-inset,neck_w/2-inset],
        [shoulder-inset,neck_w/2-inset],[shoulder-inset,tw/2-inset],
        [top+inset,tw/2-inset]],max(.0005,p["tray_corner_radius"]-inset))
    add("tray","white_pad_rim",rim_mesh(outline,pad_outline,pad_depth),
        [0,0,offset+tt/2-pad_depth/2],collision=False)
    pad_z = offset+tt/2-p["pad_relief"]-p["pad_thickness"]/2
    add("tray","continuous_rubber_insert",extrude(pad_outline,p["pad_thickness"]),
        [0,0,pad_z],"pad",False)
    relief = diamond_relief(pad_outline,p["pad_diamond_pitch"],p["pad_relief"],
                           pad_z+p["pad_thickness"]/2)
    add("tray","diamond_pad_surface",relief,[0,0,0],"pad_ridge",False)
    for side in [-1,1]:
        y=side*.018
        cylinder("tray",f"upper_side_knuckle_{side}",p["upper_hinge_radius"],.011,[0,y,0],collision=True)
        add("tray",f"upper_mount_web_{side}",plate(.012,.010,offset,.003),[0,y,offset/2])
        ycap=side*(p["upper_hinge_width"]/2-p["hinge_endcap_thickness"]/2)
        cylinder("tray",f"upper_round_cap_{side}",p["upper_hinge_endcap_radius"],
            p["hinge_endcap_thickness"],[0,ycap,0])

    for side in [-1,1]:
        hook_start=len(pieces["tray"])
        y = side*p["hook_center_spacing"]/2
        hx, hz = bottom-.004, offset-p["hook_pivot_setback"]
        box("tray",f"hook_root_bridge_{side}",[.009,.005,.004],
            [hx,side*(neck_w/2+.0015),offset-tt/2-.001])
        section = p["hook_section_thickness"]
        hp = hook_profile(p["hook_projection"],p["hook_lip"],
                          p["hook_curve_radius"],section)
        add("tray",f"curved_phone_hook_{side}",in_xz(hp,p["hook_width"]),
            [hx,y,hz],collision=False)
        box("tray",f"hook_floor_collision_{side}",
            [section,p["hook_width"],p["hook_projection"]],
            [hx,y,hz+p["hook_projection"]/2],visual=False)
        box("tray",f"hook_lip_collision_{side}",
            [p["hook_lip"],p["hook_width"],section],
            [hx-p["hook_lip"]/2,y,hz+p["hook_projection"]],visual=False)
        cylinder("tray",f"hook_pivot_{side}",p["hook_pivot_radius"],
                 p["hook_width"],[hx,y,hz],collision=True)
        cap_y = y+side*(p["hook_width"]/2+.0004)
        cylinder("tray",f"hook_pin_disc_{side}",p["hook_pivot_radius"]*.55,
            p["hook_pivot_cap_thickness"],[hx,cap_y,hz],"metal")
        box("tray",f"hook_pin_slot_{side}",
            [.001,.0005,p["hook_pivot_radius"]*.8],
            [hx,cap_y+side*.0006,hz],"slot",False)
        box("tray",f"hook_contact_pad_{side}",
            [section*.5,p["hook_width"]-.002,p["hook_projection"]*.55],
            [hx-section*.6,y,hz+p["hook_projection"]*.45],"pad",False)
        # Hooks have their own visible pivots in the real object. Keep them
        # folded as in the starting photograph, without adding task DOFs.
        rotation=trimesh.transformations.rotation_matrix(math.radians(p["fixed_hook_rotation_deg"]),[0,1,0],point=[hx,y,hz])
        for item in pieces["tray"][hook_start:]:
            item["mesh"].apply_transform(rotation)
    return pieces,pivot
