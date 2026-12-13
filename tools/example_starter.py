"""Example: a starter profile for another model. Copy, rename, edit, save: it appears in Body composition > Starter profile.
A starter only has to PAINT the groups. Use link.body(), link.group(name) (skin weights of a bone group) and any maths you like, then write the
groups with link.write_group(ob, name, weights). Group names to paint: fat_*, muscle_*, bone_* (see composition.py for the template names and
what each style does). Everything comes from `link`, so the tool works whatever folder name the add-on is installed under."""


def paint(ob):
    import numpy as np
    n = len(ob.data.vertices)
    P = np.array([list(v.co) for v in ob.data.vertices])
    z = P[:, 2]
    zmin, zmax = z.min(), z.max()
    t = (z - zmin) / max(zmax - zmin, 1e-6)
    # toy example: belly fat around 45 % of the height, only on the front half of the body
    belly = np.exp(-((t - 0.45) / 0.07) ** 2) * (P[:, 0] > 0)
    link.write_group(ob, "fat_belly", belly)
    return "painted fat_belly (toy example)"


link.register_starter("Example (toy)", paint, "Shows how to make a starter profile for your own model")
