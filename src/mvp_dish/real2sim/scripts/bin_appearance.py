"""Isaac visual finishes for the video-informed container shells.

The USDs retain opaque PreviewSurface materials so they remain legible in USD
viewers. Isaac's OmniGlass MDL supplies the translucent plastic finish at render
time; its material bindings do not alter the contact meshes.
"""

import isaaclab.sim as sim_utils
import omni.usd
from pxr import Gf, Sdf, UsdShade


PLASTIC_SHELLS = {
    "yellow_tray": ("molded_shell", (0.55, 0.34, 0.06), 0.28),
    "white_deep_bin": ("molded_shell", (0.76, 0.80, 0.75), 0.48),
    "amber_round_bin": ("tapered_translucent_shell", (0.28, 0.12, 0.055), 0.22),
}


def apply_bin_appearance(asset_name: str, bin_prim_path: str) -> None:
    """Bind tinted refractive plastic to a bin's wall mesh in an Isaac stage."""
    if asset_name not in PLASTIC_SHELLS:
        return  # The perforated basket is open through its actual lattice.
    shell_name, color, roughness = PLASTIC_SHELLS[asset_name]
    material_path = f"/World/Looks/{asset_name}_translucent_plastic"
    glass = sim_utils.GlassMdlCfg(
        glass_color=color, frosting_roughness=roughness, glass_ior=1.49
    )
    glass.func(material_path, glass)
    # OmniGlass's default white reflection washes out the pigment on these thin
    # molded walls. Tint the specular reflection as well as transmission.
    shader = UsdShade.Shader.Get(omni.usd.get_context().get_stage(), material_path + "/Shader")
    shader.CreateInput("reflection_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sim_utils.bind_visual_material(
        f"{bin_prim_path}/Geometry/{shell_name}", material_path
    )
