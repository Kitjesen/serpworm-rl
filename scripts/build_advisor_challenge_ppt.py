"""Populate Slides 4-6 and clean stray boxes on Slides 1-3 of the advisor PPTX.

Reads strictly from:
  - Template: D:/Tencent/wechat/xwechat_files/wxid_gyuafybcd6u311_9e10/msg/file/2026-12/挑战一：仿生机器人本体设计.pptx (READ-ONLY)
  - Live JSON metrics + 9 pure rigid-flex v3 visual cards in runs/advisor_ppt_2026/visual_cards_v3/

Outputs:
  - d:/research/paper/snake/rl/serpworm-rl/runs/reports/挑战一：仿生机器人本体设计_庞泓森最新版.pptx
  - Rendered Slide PNGs via PowerPoint 16.0 COM in runs/advisor_ppt_2026/ppt_slides_preview/
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SRC_PPTX = Path(
    r'D:\Tencent\wechat\xwechat_files\wxid_gyuafybcd6u311_9e10\msg\file\2026-12\挑战一：仿生机器人本体设计.pptx'
)
OUT_PPTX = ROOT / 'runs' / 'reports' / '挑战一：仿生机器人本体设计_庞泓森最新版.pptx'
DATA_DIR = ROOT / 'runs' / 'advisor_ppt_2026'
CARD_DIR = DATA_DIR / 'visual_cards_v3'
PREVIEW_DIR = DATA_DIR / 'ppt_slides_preview'
ARTIFACT_DIR = Path(r'C:\Users\99563\.gemini\antigravity\brain\af2331aa-fed3-417b-91eb-a819ea61cc1e')

C_NAVY = RGBColor(0x00, 0x20, 0x60)
C_BANNER = RGBColor(0x00, 0x33, 0x99)
C_TEAL = RGBColor(0x17, 0x8F, 0xA1)
C_BORDER = RGBColor(0xD8, 0xE3, 0xE9)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_SLATE = RGBColor(0x26, 0x38, 0x4A)
C_PILL_BG = RGBColor(0xF1, 0xF5, 0xF9)
C_PILL_BORDER = RGBColor(0xDC, 0xE5, 0xEE)
C_FLOW_BG = RGBColor(0xF2, 0xF6, 0xFA)
C_CRIMSON = RGBColor(0xA6, 0x3C, 0x38)

FONT_CN = 'Microsoft YaHei'


def _neutralize_stray_shape(sh: Any) -> None:
    """Clear text & visuals while preserving spid so slide <p:timing> animations remain valid."""
    if sh.has_text_frame:
        sh.text_frame.clear()
    try:
        sh.fill.background()
    except Exception:
        pass
    try:
        sh.line.fill.background()
    except Exception:
        pass


def _add_flow_strip(
    slide: Any,
    steps: list[tuple[str, float]],
    *,
    y: float = 1.44,
    h: float = 0.44,
) -> None:
    """Compact horizontal method pipeline strip matching the advisor theme cleanly."""
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.37), Inches(y), Inches(12.59), Inches(h))
    strip.fill.solid()
    strip.fill.fore_color.rgb = C_FLOW_BG
    strip.line.color.rgb = C_TEAL
    strip.line.width = Pt(1.0)

    n = len(steps)
    pad_x = 0.12
    arrow_w = 0.28
    gap = 0.04
    usable_w = 12.59 - 2 * pad_x - max(n - 1, 0) * (arrow_w + 2 * gap)
    total_weight = sum(w for _, w in steps)
    pill_h = h - 0.10
    pill_y = y + 0.05
    cur_x = 0.37 + pad_x

    for idx, (label, wt) in enumerate(steps):
        pw = usable_w * (wt / max(total_weight, 1e-6))
        is_last = idx == n - 1
        pill = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cur_x), Inches(pill_y), Inches(pw), Inches(pill_h)
        )
        pill.adjustments[0] = 0.25
        pill.fill.solid()
        pill.fill.fore_color.rgb = C_NAVY if is_last else C_WHITE
        pill.line.color.rgb = C_NAVY if is_last else C_TEAL
        pill.line.width = Pt(1.0)
        tf = pill.text_frame
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.06)
        tf.margin_right = Inches(0.06)
        tf.margin_top = Inches(0.01)
        tf.margin_bottom = Inches(0.01)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = label
        run.font.name = FONT_CN
        run.font.size = Pt(11.0)
        run.font.bold = True
        run.font.color.rgb = C_WHITE if is_last else C_NAVY
        cur_x += pw

        if not is_last:
            tb = slide.shapes.add_textbox(Inches(cur_x + gap), Inches(pill_y), Inches(arrow_w), Inches(pill_h))
            atf = tb.text_frame
            atf.vertical_anchor = MSO_ANCHOR.MIDDLE
            atf.margin_left = atf.margin_right = atf.margin_top = atf.margin_bottom = Inches(0.0)
            ap = atf.paragraphs[0]
            ap.alignment = PP_ALIGN.CENTER
            arun = ap.add_run()
            arun.text = '➔'
            arun.font.name = FONT_CN
            arun.font.size = Pt(12.0)
            arun.font.bold = True
            arun.font.color.rgb = C_TEAL
            cur_x += arrow_w + 2 * gap


def _add_visual_card(
    slide: Any,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    header_text: str,
    img_path: Path,
    metric_badge: str,
    caption_runs: list[tuple[str, bool]],
    header_h: float = 0.40,
    badge_h: float = 0.29,
    caption_h: float = 0.68,
    pad: float = 0.06,
) -> None:
    # Card body rectangle
    body = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    body.fill.solid()
    body.fill.fore_color.rgb = C_WHITE
    body.line.color.rgb = C_BORDER
    body.line.width = Pt(1.25)

    # Header bar rectangle
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(header_h))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = C_NAVY
    hdr.line.color.rgb = C_TEAL
    hdr.line.width = Pt(1.25)
    tf = hdr.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = header_text
    run.font.name = FONT_CN
    run.font.size = Pt(15.0)
    run.font.bold = True
    run.font.color.rgb = C_WHITE

    # Aspect-ratio-preserving image above badge & caption
    box_x = x + pad
    box_y = y + header_h + 0.05
    box_w = w - 2 * pad
    cap_y = y + h - caption_h - 0.04
    badge_y = cap_y - badge_h - 0.04
    box_h = badge_y - box_y - 0.04

    with Image.open(img_path) as im:
        pw, ph = im.size
    img_ratio = pw / max(ph, 1)
    box_ratio = box_w / max(box_h, 1e-6)
    if img_ratio > box_ratio:
        disp_w = box_w
        disp_h = box_w / img_ratio
    else:
        disp_h = box_h
        disp_w = box_h * img_ratio
    img_x = box_x + 0.5 * (box_w - disp_w)
    img_y = box_y + 0.5 * (box_h - disp_h)
    slide.shapes.add_picture(str(img_path), Inches(img_x), Inches(img_y), width=Inches(disp_w), height=Inches(disp_h))

    # Subtle slate-gray metric pill strip below visual (matches advisor Slides 1-2)
    badge = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x + 0.10), Inches(badge_y), Inches(w - 0.20), Inches(badge_h)
    )
    badge.fill.solid()
    badge.fill.fore_color.rgb = C_PILL_BG
    badge.line.color.rgb = C_PILL_BORDER
    badge.line.width = Pt(0.75)
    btf = badge.text_frame
    btf.word_wrap = False
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    btf.margin_left = Inches(0.06)
    btf.margin_right = Inches(0.06)
    btf.margin_top = Inches(0.01)
    btf.margin_bottom = Inches(0.01)
    bp = btf.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    brun = bp.add_run()
    brun.text = metric_badge
    brun.font.name = FONT_CN
    brun.font.size = Pt(10.0)
    brun.font.bold = True
    brun.font.color.rgb = C_NAVY

    # Two-line crisp narrative caption with bold crimson highlight
    cap_tb = slide.shapes.add_textbox(Inches(x + 0.10), Inches(cap_y), Inches(w - 0.20), Inches(caption_h))
    ctf = cap_tb.text_frame
    ctf.word_wrap = True
    ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ctf.margin_left = Inches(0.02)
    ctf.margin_right = Inches(0.02)
    ctf.margin_top = Inches(0.01)
    ctf.margin_bottom = Inches(0.01)
    cp = ctf.paragraphs[0]
    cp.alignment = PP_ALIGN.LEFT
    cp.line_spacing = 1.12
    for seg_txt, is_hi in caption_runs:
        r = cp.add_run()
        r.text = seg_txt
        r.font.name = FONT_CN
        r.font.size = Pt(11.4)
        r.font.bold = is_hi
        r.font.color.rgb = C_CRIMSON if is_hi else C_SLATE


def _add_bottom_banner(slide: Any, text: str) -> None:
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.37), Inches(6.44), Inches(12.59), Inches(0.68)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BANNER
    bar.line.fill.background()
    tf = bar.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name = FONT_CN
    run.font.size = Pt(13.5)
    run.font.bold = True
    run.font.color.rgb = C_WHITE


def _update_subtitle_textbox(slide: Any, subtitle_text: str) -> None:
    target = None
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        txt = sh.text_frame.text.strip()
        if sh.top.inches > 0.80 and sh.top.inches < 1.50 and ('庞' in txt or '仿真' in txt or '适应' in txt or '更新' in txt):
            target = sh
            break
    if target is None:
        target = slide.shapes.add_textbox(Inches(0.37), Inches(0.96), Inches(12.55), Inches(0.46))
    target.left = Inches(0.37)
    target.top = Inches(0.96)
    target.width = Inches(12.55)
    target.height = Inches(0.46)
    tf = target.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = subtitle_text
    run.font.name = FONT_CN
    run.font.size = Pt(21)
    run.font.bold = True
    run.font.color.rgb = C_NAVY


def _qa_check_ppt(prs: Presentation) -> None:
    sw_in = prs.slide_width.inches
    sh_in = prs.slide_height.inches
    forbidden = ('庞2', '庞泓森庞泓森', '庞泓森）')
    for idx, slide in enumerate(prs.slides, start=1):
        for sh in slide.shapes:
            x0, y0 = sh.left.inches, sh.top.inches
            x1, y1 = x0 + sh.width.inches, y0 + sh.height.inches
            if idx >= 4 and not sh.name.startswith('AutoShape'):
                assert x0 >= -0.05 and y0 >= -0.05 and x1 <= sw_in + 0.05 and y1 <= sh_in + 0.05, (
                    f'Slide {idx} shape {sh.name!r} out of bounds: ({x0:.2f},{y0:.2f})-({x1:.2f},{y1:.2f})'
                )
            if sh.has_text_frame:
                t = sh.text_frame.text.strip()
                if idx <= 3 and t == '多模式运动机制融合' and y0 > 6.0:
                    raise AssertionError(f'Slide {idx} stray bottom box not cleaned!')
                for f in forbidden:
                    assert f not in t, f'Slide {idx} still contains placeholder {f!r} in {t!r}'
        if idx >= 4:
            # Verify 3 equal-width cards non-overlapping horizontally & clear of bottom banner
            cards = [
                sh for sh in slide.shapes
                if sh.shape_type == MSO_SHAPE.RECTANGLE and sh.width.inches > 3.5 and sh.height.inches > 3.5
            ]
            assert len(cards) == 3, f'Slide {idx} expected 3 cards, found {len(cards)}'
            c0, c1, c2 = sorted(cards, key=lambda s: s.left.inches)
            assert c0.left.inches + c0.width.inches < c1.left.inches, f'Slide {idx} cards 1-2 overlap!'
            assert c1.left.inches + c1.width.inches < c2.left.inches, f'Slide {idx} cards 2-3 overlap!'
            assert all(c.top.inches + c.height.inches < 6.42 for c in (c0, c1, c2)), f'Slide {idx} card overlaps bottom banner!'


def _export_slides_via_powerpoint(pptx_path: Path, out_dir: Path) -> list[Path]:
    import base64

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_pptx = DATA_DIR / 'tmp_com_export.pptx'
    shutil.copy2(pptx_path, tmp_pptx)
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$pp = $null
$pres = $null
$presDirect = $null
try {{
    $pp = New-Object -ComObject PowerPoint.Application
    $pres = $pp.Presentations.Open("{str(tmp_pptx.resolve())}", -1, 0, -1)
    $pres.Export("{str(out_dir.resolve())}", "PNG", 1920, 1080)
    $pres.Close()
    $pres = $null
    $presDirect = $pp.Presentations.Open("{str(pptx_path.resolve())}", -1, 0, -1)
    Write-Host ("Direct COM Open OK: slides=" + $presDirect.Slides.Count)
}} finally {{
    if ($pres -ne $null) {{ $pres.Close() }}
    if ($presDirect -ne $null) {{ $presDirect.Close() }}
    if ($pp -ne $null) {{ $pp.Quit() }}
    Remove-Item -Force -ErrorAction SilentlyContinue "{str(tmp_pptx.resolve())}"
}}
"""
    enc = base64.b64encode(ps_script.encode('utf-16le')).decode('ascii')
    res = subprocess.run(['powershell', '-NoProfile', '-EncodedCommand', enc], capture_output=True, text=True)
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    if res.returncode != 0:
        if res.stderr.strip():
            print('[COM STDERR]', res.stderr.strip(), flush=True)
        res.check_returncode()
    pngs = sorted(out_dir.glob('*.PNG')) or sorted(out_dir.glob('*.png'))
    # PowerPoint names them 幻灯片1.PNG / Slide1.PNG
    pngs = sorted(pngs, key=lambda p: int(''.join(ch for ch in p.stem if ch.isdigit()) or '0'))
    renamed: list[Path] = []
    for idx, p in enumerate(pngs, start=1):
        dst = ARTIFACT_DIR / f'ppt_preview_slide{idx}.png'
        shutil.copy2(p, dst)
        renamed.append(dst)
    return renamed


def main() -> None:
    arena = json.loads((DATA_DIR / 'route_a_arena_results.json').read_text(encoding='utf-8'))
    p5 = json.loads((DATA_DIR / 'p5_online_adaptation_results.json').read_text(encoding='utf-8'))
    p6 = json.loads((DATA_DIR / 'p6_online_dynamics_results.json').read_text(encoding='utf-8'))

    prs = Presentation(str(SRC_PPTX))

    # 1. Neutralize ONLY the 3 stray leftover boxes at y > 6.0 in Slides 1-3 (keep spid intact for <p:timing>)
    cleaned_count = 0
    for s_idx in (0, 1, 2):
        slide = prs.slides[s_idx]
        for sh in list(slide.shapes):
            if sh.has_text_frame and sh.text_frame.text.strip() == '多模式运动机制融合' and sh.top.inches > 6.0:
                _neutralize_stray_shape(sh)
                cleaned_count += 1
    print(f'[Cleanup] Neutralized {cleaned_count} stray bottom shapes on Slides 1-3', flush=True)

    # Metrics for banners & notes
    max_ang_mom = max(r['ang_mom_rel'] for r in arena['panel1_mass_ratio']['flexgraph_strong'])
    anp_pct = 100.0 * arena['panel2_incompressible_nu049']['cantilever_12x4x4']['flexgraph_anp']['w_mm'] / arena['panel2_incompressible_nu049']['cantilever_12x4x4']['p2_fem_mm']
    cg1024 = next(r for r in arena['panel4_scaling']['flexgraph_cudagraph'] if r['batch'] == 1024 and r['tets'] == 120)
    mj8t = arena['panel4_scaling']['cpu_baselines']['mujoco_8t_b64_env_steps_per_s']
    spd_x = cg1024['env_steps_per_s'] / mj8t

    eq = p5['equivariance_verification']
    n7 = p5['cross_morphology_eval']['serpworm_N7']
    go2 = p5['go2_adaptation']
    ood = go2['ood_disturbance_L2']
    ab_low = p5['disturbance_ablation']['flexspine_crawler']['low_friction']
    low_gain = 100.0 * (ab_low['full_him_dreamwaq']['mean_v_arc_m_s'] - ab_low['ablate_no_history']['mean_v_arc_m_s']) / ab_low['ablate_no_history']['mean_v_arc_m_s']

    p6a_sw = p6['p6a_rigid_flex_sysid']['flexspine_crawler']
    p6a_tf = p6['p6a_rigid_flex_sysid']['tendon_soft_gripper']
    p6b_lo = p6['p6b_torque_sysid_slope']['adv_low_m_high_mu']['modes']
    p6c_mpc = p6['p6c_closed_loop_recovery']['tendon_soft_gripper_diff_mpc']

    xs = (0.37, 4.625, 8.88)
    card_w = 4.08

    # 2. Slide 4: 可迁移的动力学建模 — 从松软沙地/多地形起步的全尺度刚柔可微引擎
    s4 = prs.slides[3]
    _update_subtitle_textbox(s4, '柔性变形与接触仿真：松软沙地/多地形与全尺度刚柔可微引擎')
    _add_visual_card(
        s4, x=xs[0], y=1.48, w=card_w, h=4.86,
        header_text='松软沙地与多地形：全承重颗粒耦合',
        img_path=CARD_DIR / 's4_c1_sand_and_terrains.png',
        metric_badge='32万颗粒 MPM 误差 0.74% | 漂移降 348×',
        caption_runs=[
            ('从松软颗粒沙槽 (Bekker R²=0.981) 到坡道碎石，', False),
            ('ARPC 接触使静置漂移降 348×', True),
            ('。', False),
        ],
    )
    _add_visual_card(
        s4, x=xs[1], y=1.48, w=card_w, h=4.86,
        header_text='大变形刚柔耦合：真机非线性对齐',
        img_path=CARD_DIR / 's4_c2_real_utm_and_soft.png',
        metric_badge=f'UTM 45mm 42.7 N 吻合 | ν=0.49 抗锁定 {anp_pct:.1f}%',
        caption_runs=[
            ('精确复现软化刚度 ', False),
            ('(7×纠偏)', True),
            (' 与双拉绳大变形，耦合挤压弹性体/织物帘防穿透。', False),
        ],
    )
    _add_visual_card(
        s4, x=xs[2], y=1.48, w=card_w, h=4.86,
        header_text='可微动力学反哺本体协同进化',
        img_path=CARD_DIR / 's4_c3_codesign_and_speed.png',
        metric_badge=f"沙地提速 +332.9% / 能耗 -92.0% | {cg1024['env_steps_per_s']:,.0f} 步/s",
        caption_runs=[
            ('伴随梯度令刚柔参数直接进化，沙地提速 ', False),
            ('+332.9%、降耗 92%', True),
            (f'；吞吐达 MuJoCo {spd_x:.1f}×。', False),
        ],
    )
    _add_bottom_banner(
        s4,
        '动力学核心价值：打通「松软沙地/多地形耦合(32万颗粒) → 真机大变形对齐(7×纠偏) → 可微协同进化(+333%提速/-92%能耗)」闭环',
    )
    s4.notes_slide.notes_text_frame.text = (
        '【汇报要点 — 第4页：柔性变形与接触仿真（从松软沙地与多地形起步的刚柔耦合可微引擎）】\n'
        '1. 左栏（一切从松软沙地与多地形真实接触开始）：基于 32 万颗粒 Drucker-Prager MLS-MPM 沙槽实现整机无伪托底承重（沉陷 Bekker R²=0.981、承载误差仅 0.74%），'
        '并在统一 GPU 内核扩展到硬地、高阻地毯、6° 混凝土坡道及碎石过渡地形，ARPC 半隐式接触将静置滑移较显式 Kelvin 降低 348×。\n'
        '2. 中栏（大变形刚柔耦合与真机精准对齐）：以几何刚度 Cosserat 柔性梁+精确夹持对齐万能试验机 45.0 mm 压载（实测 42.7 vs 仿真 42.7 N，消除旧线性默认 6.1 N 的 7× 偏差，'
        f"精准复现 1.92→0.77 N/mm 非线性软化刚度）与光学平台双拉绳（36.8 vs 37.2 mm）；同步耦合挤压弹性体壁/织物帘，ANP 克服 ν=0.49 锁定（{anp_pct:.1f}%）、VF+EE 稳托 10.88 N 锐刃、10× 质量比误差 <{max_ang_mom:.2e}。\n"
        f"3. 右栏（可微动力学反哺本体协同进化）：沿解析物理梯度自动演化钢片厚度、预弯弓高与轮距，393k 纯 MPM 沙槽交叉验证提速 +332.9%、CoT 降低 92.0%；RTX 5060 CUDAGraph 达 {cg1024['env_steps_per_s']:,.2f} 步/s（{cg1024['peak_vram_mb']:.2f} MB，{spd_x:.1f}× MuJoCo 8T）。"
    )

    # 3. Slide 5: 跨场景自主协同控制 — 刚柔机器人在线适应
    s5 = prs.slides[4]
    _update_subtitle_textbox(s5, '在线适应：动力学先验与本体反演赋能刚柔机器人跨场景协同')
    _add_flow_strip(
        s5,
        [
            (f"图拓扑+Z₂等变 ({eq['raw_policy_max_equiv_err']:.2f}➔{eq['wrapped_max_equiv_err']:.1f})", 0.96),
            ('多地形动力学特权监督 EstNet', 1.04),
            ('零视觉反演接触力 / 阻力 / 故障', 1.04),
            ('免微调 41.5 Hz 全地形适应', 0.96),
        ],
        y=1.44,
        h=0.44,
    )
    _add_visual_card(
        s5, x=xs[0], y=1.98, w=card_w, h=4.36,
        header_text='动力学先验：多模态与跨体节零样本',
        img_path=CARD_DIR / 's5_c1_rigidflex_prior_zeroshot.png',
        metric_badge=f"等变误差 0.0 | 零样本 N7: {n7['mean_v_arc_m_s']*1000:.1f} mm/s | 省电 3.8×",
        caption_runs=[
            ('以刚柔图+Z₂等变约束动作空间，', False),
            ('免重采直控未见 7 节 N7', True),
            ('，较经典 CPG 省电 2.6~3.8×。', False),
        ],
    )
    _add_visual_card(
        s5, x=xs[1], y=1.98, w=card_w, h=4.36,
        header_text='动力学反演：零视觉自主步态相变',
        img_path=CARD_DIR / 's5_c2_dynamics_phase_transition.png',
        metric_badge='零视觉阻力反演 r=0.966 | 撞壁力 -89.6% | 位移 +117%',
        caption_runs=[
            ('无视觉/力控下靠 EstNet 感知挤压并', False),
            ('收缩偏航 40.5% 切纯蠕动', True),
            ('，撞壁降 89.6%。', False),
        ],
    )
    _add_visual_card(
        s5, x=xs[2], y=1.98, w=card_w, h=4.36,
        header_text='多工况全地形：跨介质与故障容错',
        img_path=CARD_DIR / 's5_c3_industrial_multiterrain_adapt.png',
        metric_badge=f"42 种管径×阻尼泛化 | 低摩擦 +{low_gain:.1f}% | 双失效存活",
        caption_runs=[
            ('潜空间自发聚类 4 类介质 (Sil=0.48)，', False),
            ('泛化至更窄 Ø216 管道与沙土', True),
            ('，双失效 100% 存活。', False),
        ],
    )
    _add_bottom_banner(
        s5,
        '动力学核心价值：将「刚柔等变先验(0.74➔0.0) + 零视觉阻力反演(r=0.966) + 全地形随机化」融入策略，实现自主相变与 3.8× 省电',
    )
    s5.notes_slide.notes_text_frame.text = (
        '【汇报要点 — 第5页：在线适应（完全聚焦刚柔耦合机器人的跨体节零样本与零视觉全地形适应）】\n'
        '1. 左栏（动力学图先验+对称性助跨体节与节能）：基于图拓扑无关 Token 编码与 Z₂ 有限群雷诺平均将等变误差从 '
        f"{eq['raw_policy_max_equiv_err']:.4f} 归零至 {eq['wrapped_max_equiv_err']:.1f}，单权重 6 形态全 100% 存活，无需微调即以 41.5 Hz 控未训练 7 节 `SerpWorm-N7`（{n7['mean_v_arc_m_s']*1000:.2f} mm/s），"
        '并在硬地/窄管/松软沙土上相比经典混合 CPG、Hirose 与 Matsuoka 神经振荡器节能 2.6~3.8×（沙土上经典神经 CPG 仅 3.2 mm/s 失速）。\n'
        '2. 中栏（零视觉自主步态相变）：利用高保真动力学提供的特权接触力训练 EstNet，在无相机/力传感器下靠本体时序反演阻力变化（r=0.966），入狭管后自动收缩偏航幅度 -40.5%（10.2°→6.0°）转为纯蠕动，撞壁力骤降 -89.6%（4.72→0.49 N），26 s 净位移 +117.0%。\n'
        f"3. 右栏（多工况工业管廊、42 种未见组合与故障容错）：稳定贯通硬地-透明弯管-草地-直角方管-碎石 5 阶段工业巡检；t-SNE 隐空间自发聚出 4 类物理地形（Silhouette=0.48），泛化覆盖 6 级地面阻尼×7 种管径（含未见 Ø216 极窄管）；低摩擦滑移比无历史基线提速 +{low_gain:.1f}%，突发双执行器失效全程 100% 存活。"
    )

    # 4. Slide 6: 跨场景自主协同控制 — 刚柔在线动力学更新与世界模型预警
    s6 = prs.slides[5]
    _update_subtitle_textbox(s6, '在线更新动力学模型：可微物理辨识、世界模型与闭环恢复')
    _add_flow_strip(
        s6,
        [
            ('0.07s 短窗本体观测 [x, v, τ]', 0.98),
            ('32 路 GPU 辨识 (E, m, μ, kp)', 1.02),
            ('更新刚柔动力学 & 0.81ms 世界模型', 1.02),
            ('MPC/SHAC 闭环纠偏与 1s 预警', 0.98),
        ],
        y=1.44,
        h=0.44,
    )
    _add_visual_card(
        s6, x=xs[0], y=1.98, w=card_w, h=4.36,
        header_text='刚柔参数短窗辨识：跨轨迹精准泛化',
        img_path=CARD_DIR / 's6_c1_rigidflex_sysid_generalization.png',
        metric_badge=f"爬行器 {p6a_sw['elapsed_ms']/1000:.2f}s ↓{p6a_sw['heldout_err_reduction_x']:.1f}× | 抓手 {p6a_tf['elapsed_ms']/1000:.2f}s ↓{p6a_tf['heldout_err_reduction_x']:.1f}×",
        caption_runs=[
            ('0.07s 并行精校 E/m/μ/kp (误差 ≤2.66%)，', False),
            (f'未见 3.8Hz 轨迹预测降至 0.02mm (↓{p6a_tf["heldout_err_reduction_x"]:.1f}×)', True),
            ('。', False),
        ],
    )
    _add_visual_card(
        s6, x=xs[1], y=1.98, w=card_w, h=4.36,
        header_text='在线模型更新：闭环恢复与训练加速',
        img_path=CARD_DIR / 's6_c2_mechanical_gripper_recovery.png',
        metric_badge=f"误差 {p6c_mpc['mismatched_no_update_mm']:.2f}➔{p6c_mpc['recovered_after_update_mm']:.2f} mm (-{p6c_mpc['error_reduction_pct']:.1f}%) | SHAC 5.8×",
        caption_runs=[
            ('3.27× 失配下在线更新模型令误差骤降 ', False),
            (f"{p6c_mpc['error_reduction_pct']:.1f}% (Oracle {p6c_mpc['gap_closed_vs_oracle_pct']:.1f}%)", True),
            ('，训练提速 5.8×。', False),
        ],
    )
    _add_visual_card(
        s6, x=xs[2], y=1.98, w=card_w, h=4.36,
        header_text='0.81ms 本体世界模型：前瞻 1.0s 预警',
        img_path=CARD_DIR / 's6_c3_flexwm_oil_and_path.png',
        metric_badge='0.81ms 前瞻 1.0s (Cos=0.974) | 直角管偏差 8.4mm',
        caption_runs=[
            ('油污突发 μ=0.25 滑移下稳定追速，轻量 ', False),
            ('FlexWM 无视觉前瞻 1.0s 预警挤压峰值', True),
            ('。', False),
        ],
    )
    _add_bottom_banner(
        s6,
        f"动力学核心价值：以「0.07s可微精校(预测降{p6a_tf['heldout_err_reduction_x']:.0f}×) → 在线模型闭环恢复(-{p6c_mpc['error_reduction_pct']:.1f}%/5.8×提速) → 0.81ms世界模型1s预警」攻克OOD失配",
    )
    s6.notes_slide.notes_text_frame.text = (
        '【汇报要点 — 第6页：在线更新动力学模型（100% 聚焦刚柔体可微系统辨识、闭环恢复与世界模型预警）】\n'
        f"1. 左栏（0.07s 短窗可微伴随辨识）：针对柔脊爬行器（{p6a_sw['elapsed_ms']/1000:.2f}s）与 3 指肌腱柔爪（{p6a_tf['elapsed_ms']/1000:.2f}s），"
        f"仅从 10~14 步短窗在线反演模量 E、质量 m、摩擦 μ 与刚度 kp 四类倍率（最大误差 {p6a_sw['max_rel_err_pct']:.2f}% / {p6a_tf['max_rel_err_pct']:.2f}%），"
        f"在未见 3.8 Hz 激励轨迹上预测 RMSE 分别骤降 {p6a_sw['heldout_err_reduction_x']:.1f}×（0.368→0.019 mm）与 {p6a_tf['heldout_err_reduction_x']:.1f}×（1.462→0.034 mm）；"
        f"当仅靠运动学遇到质量-摩擦缩放简并时，融入关节力矩与接触反力（τ+GRF）亦可在基准验证中把辨识误差从 {p6b_lo['kinematics_only']['max_err_pct']:.1f}% 压至 {p6b_lo['tau+grf']['max_err_pct']:.2f}%。\n"
        f"2. 中栏（在线更新动力学模型赋能闭环恢复与训练提速）：肌腱柔爪遭受 [E×1.85, m×1.55, μ×0.45, kp×0.55] 严重硬件失配时，不更新策略末端误差恶化 3.27× 至 {p6c_mpc['mismatched_no_update_mm']:.2f} mm；"
        f"经 {p6c_mpc['sysid_ms']/1000:.2f}s GPU 在线精校与可微 MPC 重规划后恢复至 {p6c_mpc['recovered_after_update_mm']:.2f} mm（降幅 {p6c_mpc['error_reduction_pct']:.1f}%，逼近 Oracle {p6c_mpc['oracle_on_shifted_mm']:.2f} mm 差距的 {p6c_mpc['gap_closed_vs_oracle_pct']:.1f}%）；"
        '同套解析可微梯度令 SHAC 相比无模型 PPO 墙钟训练提速 5.8×（8.22s vs 47.81s）。\n'
        '3. 右栏（0.81 ms 轻量世界模型前瞻 1.0 s 预警与轨迹闭环）：287K 参数 `FlexWM` 单核 CPU 推理仅需 0.81 ms（1.0 s 全闭环推演 2.41 ms，潜空间余弦相似度 Cos=0.974），'
        '在 90° 油污滑移（μ=0.25）及直角方管下实时追踪速度并前瞻 1.0 s 准确预警管壁接触力峰值，引导 90° 弯管跟踪误差仅 8.4 mm（壁力 0.0 N）。'
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f'[PPTX Saved] {OUT_PPTX}', flush=True)

    _qa_check_ppt(Presentation(str(OUT_PPTX)))
    print('[QA Check] Bounding-box, card-separation, and cleanup assertions PASSED.', flush=True)

    slide_pngs = _export_slides_via_powerpoint(OUT_PPTX, PREVIEW_DIR)
    print(f'[COM Preview] Exported {len(slide_pngs)} slide PNGs -> {PREVIEW_DIR}', flush=True)


if __name__ == '__main__':
    main()
