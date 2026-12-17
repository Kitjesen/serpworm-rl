"""Build an academic Chinese journal-style technical paper PDF documenting
the PA12 rigid-flex multi-physics simulation platform, Corotational 3D Beam FEM,
five deformable terrain solvers (MLS-MPM / DEM / Cosserat+Bekker-Wong),
2 ms partitioned two-way contact coupling, ARPC implicit contact, verification,
and engineering boundaries.

Renders HTML5 + academic line-art inline SVGs + verified PNG figures to A4 PDF
via Playwright + local Microsoft Edge (zero CDN dependencies), then rasterizes
every page via PyMuPDF (fitz) for visual QA inspection.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import fitz
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / 'runs' / 'reports'
PREVIEW_DIR = OUT_DIR / 'whitepaper_preview'
HTML_PATH = PREVIEW_DIR / 'paper.html'
PDF_PATH = OUT_DIR / 'PA12刚柔耦合机器人仿真建模与多地形接触交互技术说明书.pdf'
EDGE_EXE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
ARTIFACT_DIR = Path(r'C:\Users\99563\.gemini\antigravity\brain\3a346e3c-5493-4b39-9b37-61c8a3028201')


def _uri(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f'Missing required figure asset: {path}')
    return path.resolve().as_uri()


def _frac(num: str, den: str) -> str:
    return f'<span class="frac"><span class="num">{num}</span><span class="den">{den}</span></span>'


def _sqrt(expr: str) -> str:
    return f'<span class="sqrt">√<span class="rad">{expr}</span></span>'


def _svg_platform_arch() -> str:
    return """
<svg viewBox="0 0 820 262" width="100%" xmlns="http://www.w3.org/2000/svg" class="diag-svg">
  <defs>
    <marker id="arrK1" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#1F2937"/>
    </marker>
    <marker id="arrB1" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2C5282"/>
    </marker>
    <marker id="arrR1" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#8B2635"/>
    </marker>
  </defs>

  <!-- Outer frame (dashed subtle boundary) -->
  <rect x="8" y="8" width="804" height="246" fill="#FFFFFF" stroke="#6B7280" stroke-width="0.9" stroke-dasharray="4,3"/>
  <text x="20" y="25" font-family="SimHei, sans-serif" font-size="10.2" fill="#1F2937">自研 GPU 多物理仿真与控制框架（serpworm + flexgraph）</text>

  <!-- Left container: High-fidelity layer -->
  <rect x="24" y="38" width="356" height="126" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.1"/>
  <line x1="24" y1="60" x2="380" y2="60" stroke="#1F2937" stroke-width="0.8"/>
  <text x="202" y="53" text-anchor="middle" font-family="SimHei, sans-serif" font-size="10.2" fill="#111111">高保真可变形介质验证层（关闭刚性平面支撑）</text>

  <rect x="36" y="70" width="104" height="44" fill="#FFFFFF" stroke="#2C5282" stroke-width="0.9"/>
  <text x="88" y="88" text-anchor="middle" font-family="SimSun, serif" font-size="9.6" font-weight="bold" fill="#111111">沙 / 土 / 泥地</text>
  <text x="88" y="103" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="8.6" fill="#374151">MLS-MPM · 67.2万</text>

  <rect x="150" y="70" width="104" height="44" fill="#FFFFFF" stroke="#2C5282" stroke-width="0.9"/>
  <text x="202" y="88" text-anchor="middle" font-family="SimSun, serif" font-size="9.6" font-weight="bold" fill="#111111">三维碎石滩</text>
  <text x="202" y="103" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="8.6" fill="#374151">GPU DEM · 1.62万</text>

  <rect x="264" y="70" width="104" height="44" fill="#FFFFFF" stroke="#2C5282" stroke-width="0.9"/>
  <text x="316" y="88" text-anchor="middle" font-family="SimSun, serif" font-size="9.6" font-weight="bold" fill="#111111">弹性植被草地</text>
  <text x="316" y="103" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="8.6" fill="#374151">Cosserat · 1.02万</text>

  <rect x="36" y="124" width="332" height="30" fill="#FFFFFF" stroke="#1F2937" stroke-width="0.85" stroke-dasharray="3,2"/>
  <text x="202" y="143" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.8" fill="#111111">2 ms 分区交错双向冲量耦合（14 圆弧 OBB + 192 钢片胶囊体）</text>

  <!-- Right container: Fast ARPC + Control layer -->
  <rect x="440" y="38" width="356" height="126" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.1"/>
  <line x1="440" y1="60" x2="796" y2="60" stroke="#1F2937" stroke-width="0.8"/>
  <text x="618" y="53" text-anchor="middle" font-family="SimHei, sans-serif" font-size="10.2" fill="#111111">高速并行训练与在线辨识层</text>

  <rect x="452" y="70" width="158" height="44" fill="#FFFFFF" stroke="#8B2635" stroke-width="0.9"/>
  <text x="531" y="88" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="9.4" font-weight="bold" fill="#111111">ARPC 隐式轮地接触</text>
  <text x="531" y="103" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="8.5" fill="#374151">车辙迟滞 · Stribeck 锁死</text>

  <rect x="626" y="70" width="158" height="44" fill="#FFFFFF" stroke="#8B2635" stroke-width="0.9"/>
  <text x="705" y="88" text-anchor="middle" font-family="SimSun, serif" font-size="9.4" font-weight="bold" fill="#111111">适应与双层在线更新</text>
  <text x="705" y="103" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="8.5" fill="#374151">内感反演 · 批辨识 + RLS</text>

  <rect x="452" y="124" width="332" height="30" fill="#FFFFFF" stroke="#1F2937" stroke-width="0.85" stroke-dasharray="3,2"/>
  <text x="618" y="143" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.8" fill="#111111">解析切线刚度直接组装至 72×72 端板 Schur 补隐式求解矩阵</text>

  <!-- Bidirectional alignment arrows -->
  <line x1="382" y1="101" x2="438" y2="101" stroke="#8B2635" stroke-width="1.1" marker-start="url(#arrR1)" marker-end="url(#arrR1)"/>
  <text x="410" y="92" text-anchor="middle" font-family="SimSun, serif" font-size="8.4" fill="#8B2635">参数标定</text>
  <text x="410" y="116" text-anchor="middle" font-family="SimSun, serif" font-size="8.4" fill="#8B2635">策略回验</text>

  <!-- Bottom unified foundation -->
  <rect x="24" y="190" width="546" height="50" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.2"/>
  <text x="297" y="210" text-anchor="middle" font-family="SimHei, sans-serif" font-size="10.2" fill="#111111">统一刚柔耦合本体内核：GPUCore（共旋三维梁有限元，Δt = 0.5 ms）</text>
  <text x="297" y="227" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.8" fill="#374151">6 节 12 端板 · 48 根 65Mn 钢片（384 梁单元 / 336 内节点）· 并行块三对角 Thomas → 72×72 Schur 补</text>

  <rect x="594" y="190" width="202" height="50" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.1"/>
  <text x="695" y="210" text-anchor="middle" font-family="SimHei, sans-serif" font-size="10.0" fill="#111111">物理渲染模块 GpuPbrCamera</text>
  <text x="695" y="227" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.6" fill="#374151">光线追踪 PBR · 轨迹直出可视化</text>

  <!-- Vertical connections -->
  <line x1="202" y1="164" x2="202" y2="188" stroke="#2C5282" stroke-width="1.1" marker-start="url(#arrB1)" marker-end="url(#arrB1)"/>
  <line x1="500" y1="164" x2="500" y2="188" stroke="#1F2937" stroke-width="1.1" marker-start="url(#arrK1)" marker-end="url(#arrK1)"/>
  <line x1="570" y1="215" x2="592" y2="215" stroke="#1F2937" stroke-width="1.0" marker-end="url(#arrK1)"/>

  <text x="210" y="180" font-family="Times New Roman, SimSun, serif" font-size="8.0" fill="#2C5282">冲量 / 位姿</text>
  <text x="508" y="180" font-family="Times New Roman, SimSun, serif" font-size="8.0" fill="#374151">切线刚度 / 状态</text>
</svg>
"""


def _svg_corotational_schur() -> str:
    return """
<svg viewBox="0 0 820 228" width="100%" xmlns="http://www.w3.org/2000/svg" class="diag-svg">
  <defs>
    <marker id="aK2" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#1F2937"/>
    </marker>
    <marker id="aB2" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2C5282"/>
    </marker>
    <marker id="aR2" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#8B2635"/>
    </marker>
  </defs>

  <!-- Panel (a): Corotational formulation -->
  <rect x="8" y="8" width="392" height="192" fill="#FFFFFF" stroke="#6B7280" stroke-width="0.9"/>

  <!-- World axes -->
  <line x1="34" y1="176" x2="86" y2="176" stroke="#1F2937" stroke-width="1.0" marker-end="url(#aK2)"/>
  <line x1="34" y1="176" x2="34" y2="124" stroke="#1F2937" stroke-width="1.0" marker-end="url(#aK2)"/>
  <text x="92" y="179" font-family="Times New Roman, serif" font-style="italic" font-size="10.2" fill="#111111">X</text>
  <text x="30" y="117" text-anchor="middle" font-family="Times New Roman, serif" font-style="italic" font-size="10.2" fill="#111111">Z</text>
  <text x="20" y="189" font-family="SimSun, serif" font-size="8.4" fill="#374151">惯性系</text>

  <!-- Rest pre-curved strip -->
  <path d="M 88 150 Q 168 62 246 112" fill="none" stroke="#6B7280" stroke-width="1.5" stroke-dasharray="5,3.5"/>
  <circle cx="88" cy="150" r="3.4" fill="#FFFFFF" stroke="#6B7280" stroke-width="1.3"/>
  <circle cx="246" cy="112" r="3.4" fill="#FFFFFF" stroke="#6B7280" stroke-width="1.3"/>
  <text x="152" y="54" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.8" fill="#4B5563">预弯参考构型 <tspan font-family="Times New Roman, serif" font-style="italic">u</tspan><tspan dy="2" font-family="Times New Roman, serif" font-size="6.8">rest</tspan></text>

  <!-- Deformed strip -->
  <path d="M 164 166 Q 254 88 358 62" fill="none" stroke="#2C5282" stroke-width="2.2"/>
  <circle cx="164" cy="166" r="4.0" fill="#2C5282"/>
  <circle cx="358" cy="62" r="4.0" fill="#2C5282"/>
  <text x="164" y="182" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.8" fill="#111111">节点 <tspan font-style="italic">k</tspan></text>
  <text x="358" y="48" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.8" fill="#111111">节点 <tspan font-style="italic">k</tspan>+1</text>

  <!-- Corotational midpoint frame -->
  <g transform="translate(260, 107) rotate(-25)">
    <line x1="0" y1="0" x2="54" y2="0" stroke="#8B2635" stroke-width="1.35" marker-end="url(#aR2)"/>
    <line x1="0" y1="0" x2="0" y2="-46" stroke="#8B2635" stroke-width="1.35" marker-end="url(#aR2)"/>
    <circle cx="0" cy="0" r="3.2" fill="#8B2635"/>
  </g>
  <text x="319" y="96" font-family="Times New Roman, serif" font-weight="bold" font-size="9.4" fill="#8B2635">e<tspan dy="2" font-size="7.0">1</tspan></text>
  <text x="234" y="54" text-anchor="middle" font-family="Times New Roman, serif" font-weight="bold" font-size="9.4" fill="#8B2635">e<tspan dy="2" font-size="7.0">3</tspan><tspan dy="-2" font-weight="normal"> (</tspan><tspan font-style="italic" font-weight="bold">r</tspan><tspan dy="2" font-size="7.0" font-style="italic">e</tspan><tspan dy="-2" font-weight="normal">)</tspan></text>
  <text x="275" y="131" font-family="SimSun, serif" font-size="8.3" fill="#8B2635">随动中点系</text>

  <!-- Rigid body motion dashed arc -->
  <path d="M 102 126 Q 126 112 152 146" fill="none" stroke="#1F2937" stroke-width="1.0" stroke-dasharray="2.5,2" marker-end="url(#aK2)"/>
  <text x="86" y="103" text-anchor="middle" font-family="SimSun, serif" font-size="8.3" fill="#1F2937">剥离大刚体</text>
  <text x="86" y="114" text-anchor="middle" font-family="SimSun, serif" font-size="8.3" fill="#1F2937">平动与转动</text>

  <text x="204" y="216" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="9.0" fill="#111111">(a) 共旋三维梁局部参考架分解</text>

  <!-- Panel (b): Block-tridiagonal Thomas -> 72x72 Schur -->
  <rect x="420" y="8" width="392" height="192" fill="#FFFFFF" stroke="#6B7280" stroke-width="0.9"/>

  <!-- Left end plate -->
  <rect x="440" y="42" width="18" height="48" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.2"/>
  <text x="449" y="69" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.0" fill="#111111">2<tspan font-style="italic">s</tspan></text>

  <!-- Arch strip with 7 interior nodes -->
  <path d="M 458 66 Q 528 24 598 66" fill="none" stroke="#2C5282" stroke-width="1.6"/>
  <circle cx="477" cy="56" r="3.1" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.3"/>
  <circle cx="494" cy="49" r="3.1" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.3"/>
  <circle cx="511" cy="45" r="3.1" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.3"/>
  <circle cx="528" cy="43" r="3.1" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.3"/>
  <circle cx="545" cy="45" r="3.1" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.3"/>
  <circle cx="562" cy="49" r="3.1" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.3"/>
  <circle cx="579" cy="56" r="3.1" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.3"/>
  <text x="528" y="81" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.2" fill="#374151">7 内节点（每节点 6 DOF）</text>
  <text x="528" y="94" text-anchor="middle" font-family="SimSun, serif" font-size="7.9" fill="#4B5563">48 根钢片互不直连</text>

  <!-- Right end plate -->
  <rect x="598" y="42" width="18" height="48" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.2"/>
  <text x="607" y="69" text-anchor="middle" font-family="Times New Roman, serif" font-size="7.4" fill="#111111">2<tspan font-style="italic">s</tspan>+1</text>

  <!-- Arrow to matrix -->
  <line x1="622" y1="66" x2="656" y2="66" stroke="#8B2635" stroke-width="1.15" marker-end="url(#aR2)"/>
  <text x="639" y="57" text-anchor="middle" font-family="SimSun, serif" font-size="8.0" fill="#8B2635">消元</text>

  <!-- Global matrix schematic -->
  <rect x="664" y="28" width="128" height="74" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.0"/>
  <rect x="668" y="32" width="82" height="42" fill="#F3F4F6" stroke="#6B7280" stroke-width="0.7" stroke-dasharray="2.5,2"/>
  <text x="709" y="50" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="8.1" fill="#374151">2016×2016</text>
  <text x="709" y="63" text-anchor="middle" font-family="SimSun, serif" font-size="7.6" fill="#4B5563">块三对角阵</text>
  <rect x="753" y="32" width="35" height="42" fill="#FFFFFF" stroke="#2C5282" stroke-width="0.7"/>
  <rect x="668" y="77" width="82" height="21" fill="#FFFFFF" stroke="#2C5282" stroke-width="0.7"/>
  <rect x="753" y="77" width="35" height="21" fill="#2C5282" stroke="#1F2937" stroke-width="0.8"/>
  <text x="770.5" y="90.5" text-anchor="middle" font-family="Times New Roman, serif" font-size="7.6" font-weight="bold" fill="#FFFFFF">72×72</text>

  <!-- 3-step pipeline -->
  <rect x="438" y="122" width="106" height="42" fill="#FFFFFF" stroke="#1F2937" stroke-width="0.9"/>
  <text x="491" y="140" text-anchor="middle" font-family="SimSun, serif" font-size="8.5" font-weight="bold" fill="#111111">1. 并行前消</text>
  <text x="491" y="155" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="7.9" fill="#374151">48 条链独立 Thomas</text>

  <line x1="544" y1="143" x2="561" y2="143" stroke="#1F2937" stroke-width="1.0" marker-end="url(#aK2)"/>

  <rect x="563" y="122" width="106" height="42" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.0"/>
  <text x="616" y="140" text-anchor="middle" font-family="SimSun, serif" font-size="8.5" font-weight="bold" fill="#111111">2. 求解 Schur 补</text>
  <text x="616" y="155" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="7.9" fill="#374151">仅解 12 端板 72 DOF</text>

  <line x1="669" y1="143" x2="686" y2="143" stroke="#1F2937" stroke-width="1.0" marker-end="url(#aK2)"/>

  <rect x="688" y="122" width="106" height="42" fill="#FFFFFF" stroke="#8B2635" stroke-width="0.9"/>
  <text x="741" y="140" text-anchor="middle" font-family="SimSun, serif" font-size="8.5" font-weight="bold" fill="#111111">3. 精确回代</text>
  <text x="741" y="155" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="7.9" fill="#374151">恢复 336 内节点速度</text>

  <text x="616" y="185" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.2" fill="#4B5563">代数等价于全局 2088×2088 隐式线性方程组求解</text>
  <text x="616" y="216" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="9.0" fill="#111111">(b) 并行块三对角 Thomas 消元与端板 Schur 补凝聚</text>
</svg>
"""


def _svg_coupling_loop() -> str:
    return """
<svg viewBox="0 0 820 154" width="100%" xmlns="http://www.w3.org/2000/svg" class="diag-svg">
  <defs>
    <marker id="aK3" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#1F2937"/>
    </marker>
    <marker id="aR3" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#8B2635"/>
    </marker>
  </defs>

  <rect x="8" y="8" width="804" height="138" fill="#FFFFFF" stroke="#6B7280" stroke-width="0.9" stroke-dasharray="4,3"/>
  <text x="20" y="25" font-family="SimHei, Times New Roman, sans-serif" font-size="9.4" fill="#1F2937">单个耦合步周期 Δt<tspan dy="2" font-size="7.2">cpl</tspan><tspan dy="-2"> = 2.0 ms（全程无刚性平面接触）</tspan></text>

  <!-- Step 1 -->
  <rect x="24" y="42" width="166" height="60" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.05"/>
  <text x="107" y="61" text-anchor="middle" font-family="SimHei, sans-serif" font-size="9.3" fill="#111111">1. 提取几何代理体</text>
  <text x="107" y="77" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.3" fill="#374151">14 圆弧胎面 OBB</text>
  <text x="107" y="91" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.3" fill="#374151">192 段钢片胶囊体</text>

  <line x1="190" y1="72" x2="220" y2="72" stroke="#1F2937" stroke-width="1.1" marker-end="url(#aK3)"/>
  <text x="205" y="64" text-anchor="middle" font-family="Times New Roman, serif" font-size="8.0" fill="#374151">x, v, ω</text>

  <!-- Step 2 -->
  <rect x="222" y="42" width="178" height="60" fill="#FFFFFF" stroke="#2C5282" stroke-width="1.15"/>
  <text x="311" y="61" text-anchor="middle" font-family="SimHei, sans-serif" font-size="9.3" fill="#111111">2. 介质子步推进</text>
  <text x="311" y="77" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.3" fill="#374151">MPM 10–14 / DEM 18</text>
  <text x="311" y="91" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.3" fill="#374151">草地 8 子步，施加 +J</text>

  <line x1="400" y1="72" x2="432" y2="72" stroke="#8B2635" stroke-width="1.15" marker-end="url(#aR3)"/>
  <text x="416" y="64" text-anchor="middle" font-family="Times New Roman, serif" font-size="8.0" fill="#8B2635">−J/Δt</text>

  <!-- Step 3 -->
  <rect x="434" y="42" width="168" height="60" fill="#FFFFFF" stroke="#8B2635" stroke-width="1.05"/>
  <text x="518" y="61" text-anchor="middle" font-family="SimHei, sans-serif" font-size="9.3" fill="#111111">3. 移轴守恒归算</text>
  <text x="518" y="77" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.3" fill="#374151">轮毂 50%/50% 分配</text>
  <text x="518" y="91" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.3" fill="#374151">胶囊 (1−u, u) 补力矩</text>

  <line x1="602" y1="72" x2="628" y2="72" stroke="#1F2937" stroke-width="1.1" marker-end="url(#aK3)"/>
  <text x="615" y="64" text-anchor="middle" font-family="Times New Roman, serif" font-size="8.0" fill="#374151">Δv</text>

  <!-- Step 4 -->
  <rect x="630" y="42" width="166" height="60" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.05"/>
  <text x="713" y="61" text-anchor="middle" font-family="SimHei, sans-serif" font-size="9.3" fill="#111111">4. 本体隐式推进</text>
  <text x="713" y="77" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.3" fill="#374151">GPUCore 推进 4 步</text>
  <text x="713" y="91" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.3" fill="#374151">(0.5 ms/步) + 舵机闭环</text>

  <!-- Return loop -->
  <path d="M 713 102 L 713 128 L 107 128 L 107 104" fill="none" stroke="#1F2937" stroke-width="1.0" marker-end="url(#aK3)"/>
  <text x="410" y="123" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="8.4" fill="#374151">更新 12 端板与 336 柔体节点状态，进入下一 2 ms 周期</text>
</svg>
"""


def _svg_contact_dual() -> str:
    return """
<svg viewBox="0 0 820 222" width="100%" xmlns="http://www.w3.org/2000/svg" class="diag-svg">
  <defs>
    <marker id="aK4" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#1F2937"/>
    </marker>
    <marker id="aB4" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2C5282"/>
    </marker>
    <marker id="aR4" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#8B2635"/>
    </marker>
  </defs>

  <!-- Panel (a): Asymmetric ratchet friction cone in rut -->
  <rect x="8" y="8" width="368" height="186" fill="#FFFFFF" stroke="#6B7280" stroke-width="0.9"/>

  <!-- Rut profile with light cross-hatch -->
  <path d="M 28 134 L 118 134 Q 158 134 190 156 Q 222 134 266 134 L 356 134" fill="none" stroke="#1F2937" stroke-width="1.35"/>
  <path d="M 28 134 L 118 134 Q 158 134 190 156 Q 222 134 266 134 L 356 134 L 356 176 L 28 176 Z" fill="#F3F4F6" stroke="none"/>
  <text x="72" y="168" text-anchor="middle" font-family="SimSun, serif" font-size="8.2" fill="#374151">塑性车辙沉陷</text>

  <!-- Wheel circle -->
  <circle cx="190" cy="112" r="40" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.35"/>
  <circle cx="190" cy="112" r="10" fill="#FFFFFF" stroke="#1F2937" stroke-width="1.0"/>
  <!-- Ratchet pawl schematic teeth -->
  <path d="M 190 72 L 195 79 L 185 79 Z" fill="#1F2937"/>
  <path d="M 225 94 L 217 95 L 221 103 Z" fill="#1F2937"/>
  <path d="M 155 94 L 159 103 L 163 95 Z" fill="#1F2937"/>
  <text x="190" y="61" text-anchor="middle" font-family="SimSun, serif" font-size="8.6" fill="#111111">单向棘轮轮毂</text>

  <!-- Forward free-rolling arrow -->
  <line x1="238" y1="106" x2="318" y2="106" stroke="#2C5282" stroke-width="1.25" marker-end="url(#aB4)"/>
  <text x="278" y="96" text-anchor="middle" font-family="SimSun, serif" font-size="8.4" fill="#2C5282">前滚自由</text>
  <text x="278" y="121" text-anchor="middle" font-family="Times New Roman, serif" font-size="8.2" fill="#2C5282">μ<tspan dy="2" font-size="6.4">fwd</tspan><tspan dy="-2"> ≈ 0.005–0.015</tspan></text>

  <!-- Normal reaction force -->
  <line x1="190" y1="154" x2="190" y2="103" stroke="#1F2937" stroke-width="1.25" stroke-dasharray="3,2" marker-end="url(#aK4)"/>
  <text x="198" y="137" font-family="Times New Roman, serif" font-style="italic" font-size="8.8" fill="#111111">J<tspan dy="2" font-size="6.4">n</tspan></text>

  <!-- Backward anchoring force -->
  <line x1="184" y1="154" x2="120" y2="154" stroke="#8B2635" stroke-width="1.3" marker-end="url(#aR4)"/>
  <text x="78" y="106" text-anchor="middle" font-family="SimSun, serif" font-size="8.3" fill="#8B2635">后退锚定锁死</text>
  <text x="78" y="121" text-anchor="middle" font-family="Times New Roman, serif" font-size="8.0" fill="#8B2635">μ<tspan dy="2" font-size="6.4">rev</tspan><tspan dy="-2"> ≈ 0.70–1.00</tspan></text>

  <!-- Asymmetric cone hint -->
  <line x1="190" y1="154" x2="132" y2="96" stroke="#8B2635" stroke-width="0.85" stroke-dasharray="3,2.5"/>
  <line x1="190" y1="154" x2="195" y2="96" stroke="#2C5282" stroke-width="0.85" stroke-dasharray="3,2.5"/>

  <text x="192" y="210" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="9.0" fill="#111111">(a) 高保真介质不对称摩擦锥与单向棘轮作用</text>

  <!-- Panel (b): ARPC Hysteresis & Stribeck -->
  <rect x="392" y="8" width="420" height="186" fill="#FFFFFF" stroke="#6B7280" stroke-width="0.9"/>

  <!-- Left sub-plot: Hunt-Crossley hysteresis -->
  <line x1="422" y1="158" x2="582" y2="158" stroke="#1F2937" stroke-width="1.05" marker-end="url(#aK4)"/>
  <line x1="422" y1="158" x2="422" y2="44" stroke="#1F2937" stroke-width="1.05" marker-end="url(#aK4)"/>
  <text x="582" y="173" text-anchor="end" font-family="SimSun, Times New Roman, serif" font-size="8.4" fill="#111111">压入深度 <tspan font-style="italic">δ</tspan></text>
  <text x="428" y="42" font-family="SimSun, Times New Roman, serif" font-size="8.4" fill="#111111">法向力 <tspan font-style="italic">F<tspan dy="2" font-size="6.4">n</tspan></tspan></text>
  <text x="502" y="30" text-anchor="middle" font-family="SimHei, sans-serif" font-size="8.8" fill="#111111">法向弹塑性滞回</text>

  <path d="M 422 158 Q 486 146 560 66" fill="none" stroke="#2C5282" stroke-width="1.65" marker-end="url(#aB4)"/>
  <path d="M 560 66 L 494 158" fill="none" stroke="#8B2635" stroke-width="1.5" stroke-dasharray="4,2.5" marker-end="url(#aR4)"/>
  <circle cx="494" cy="158" r="3.0" fill="#8B2635"/>
  <text x="468" y="114" font-family="SimSun, serif" font-size="8.0" fill="#2C5282">加载</text>
  <text x="546" y="128" font-family="SimSun, serif" font-size="8.0" fill="#8B2635">卸载(<tspan font-style="italic">γ</tspan>&gt;1)</text>
  <text x="494" y="174" text-anchor="middle" font-family="Times New Roman, serif" font-style="italic" font-size="8.4" fill="#8B2635">r<tspan dy="2" font-size="6.4" font-style="normal">rut</tspan></text>

  <!-- Subtle vertical divider -->
  <line x1="600" y1="24" x2="600" y2="176" stroke="#D1D5DB" stroke-width="0.8"/>

  <!-- Right sub-plot: Stribeck + Bristle -->
  <line x1="628" y1="158" x2="792" y2="158" stroke="#1F2937" stroke-width="1.05" marker-end="url(#aK4)"/>
  <line x1="628" y1="158" x2="628" y2="44" stroke="#1F2937" stroke-width="1.05" marker-end="url(#aK4)"/>
  <text x="792" y="173" text-anchor="end" font-family="SimSun, Times New Roman, serif" font-size="8.4" fill="#111111">滑移速度 |<tspan font-style="italic">v</tspan><tspan dy="2" font-size="6.4">slip</tspan><tspan dy="-2">|</tspan></text>
  <text x="634" y="42" font-family="SimSun, Times New Roman, serif" font-size="8.4" fill="#111111">摩擦系数 <tspan font-style="italic">μ</tspan></text>
  <text x="710" y="30" text-anchor="middle" font-family="SimHei, sans-serif" font-size="8.8" fill="#111111">Stribeck 摩擦特性</text>

  <path d="M 628 70 C 648 72, 662 118, 696 124 L 782 124" fill="none" stroke="#2C5282" stroke-width="1.7"/>
  <line x1="628" y1="124" x2="696" y2="124" stroke="#6B7280" stroke-width="0.8" stroke-dasharray="3,2"/>
  <text x="650" y="63" font-family="Times New Roman, serif" font-size="8.4" fill="#8B2635"><tspan font-style="italic">μ</tspan><tspan dy="2" font-size="6.4">s</tspan><tspan dy="-2"> (静摩擦)</tspan></text>
  <text x="740" y="116" text-anchor="middle" font-family="Times New Roman, serif" font-size="8.4" fill="#2C5282"><tspan font-style="italic">μ</tspan><tspan dy="2" font-size="6.4">k</tspan><tspan dy="-2"> (动摩擦)</tspan></text>
  <text x="636" y="146" font-family="SimSun, serif" font-size="7.9" fill="#374151">零速刷毛记忆锚定</text>

  <text x="602" y="210" text-anchor="middle" font-family="SimSun, Times New Roman, serif" font-size="9.0" fill="#111111">(b) ARPC 法向车辙滞回与切向 Stribeck 特性曲线</text>
</svg>
"""


def _build_html(v2_summ: dict[str, Any]) -> str:
    sand = v2_summ['sand']
    soil = v2_summ['soil']
    mud = v2_summ['mud']
    gravel = v2_summ['gravel']
    grass = v2_summ['grass']

    t_dir = REPO_ROOT / 'runs' / 'demos' / 'four_terrains_v2'
    cards_dir = REPO_ROOT / 'runs' / 'advisor_ppt_2026' / 'visual_cards_v3'

    utm_uri = _uri(REPO_ROOT / 'runs' / 'utm_validation' / 'utm_scene_side_by_side_preview.png')
    exp_uri = _uri(REPO_ROOT / 'runs' / 'bench_exp126_128' / 'bench_126_128_real_vs_sim_3mode_sheet.png')
    proof_uri = _uri(REPO_ROOT / 'benchmarks' / 'results' / 'fig_four_terrain_physics_proof.png')
    s5_c2_uri = _uri(cards_dir / 's5_c2_dynamics_phase_transition.png')
    s6_c2_uri = _uri(cards_dir / 's6_c2_mechanical_gripper_recovery.png')

    u_sand = _uri(t_dir / 'terrain_sand_closeup.png')
    u_soil = _uri(t_dir / 'terrain_soil_closeup.png')
    u_mud = _uri(t_dir / 'terrain_mud_closeup.png')
    u_gravel = _uri(t_dir / 'terrain_gravel_closeup.png')
    u_grass = _uri(t_dir / 'terrain_grass_closeup.png')
    route_a_uri = _uri(REPO_ROOT / 'benchmarks' / 'route_a_arena_comparison.png')
    rtf_uri = _uri(REPO_ROOT / 'benchmarks' / 'results' / 'fig4_cross_engine_rtf.png')
    tv4_uri = _uri(REPO_ROOT / 'runs' / 'demos' / 'terrain_validation' / 'terrain_physics_validation_4panel_keyframes.png')

    gravel_raw = gravel['clamp_stats']['raw_impulse_l2']
    gravel_app = gravel['clamp_stats']['applied_impulse_l2']
    gravel_ret_pct = gravel_app / gravel_raw * 100.0
    gravel_clamps = int(gravel['clamp_stats']['n_force_clamped'])

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>PA12 刚柔耦合机器人多物理仿真与多地形接触建模方法</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 18mm 17mm 18mm 17mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "SimSun", "Times New Roman", serif;
    color: #111111;
    font-size: 9.15pt;
    line-height: 1.54;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }}

  /* Title block (Chinese journal paper style) */
  .title-block {{
    text-align: center;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 0.75pt solid #111111;
  }}
  .paper-title {{
    font-family: "SimHei", "Times New Roman", sans-serif;
    font-size: 16pt;
    font-weight: bold;
    line-height: 1.32;
    color: #000000;
    margin: 0 0 6px 0;
    letter-spacing: 0.3px;
  }}
  .paper-en-title {{
    font-family: "Times New Roman", serif;
    font-size: 10.2pt;
    font-weight: bold;
    color: #222222;
    margin: 0 0 6px 0;
  }}
  .paper-author {{
    font-family: "SimSun", serif;
    font-size: 9.5pt;
    color: #111111;
    margin: 0 0 2px 0;
  }}
  .paper-meta {{
    font-family: "SimSun", "Times New Roman", serif;
    font-size: 8.2pt;
    color: #444444;
    margin: 0;
  }}

  /* Abstract & Keywords */
  .abstract-block {{
    margin: 6px 14px 10px 14px;
    font-size: 8.55pt;
    line-height: 1.50;
    text-align: justify;
    border-bottom: 0.5pt solid #999999;
    padding-bottom: 7px;
  }}
  .abstract-block p {{
    text-indent: 0;
    margin: 0 0 3px 0;
  }}
  .abs-label {{
    font-family: "SimHei", sans-serif;
    font-weight: bold;
    color: #000000;
  }}

  /* Section headings */
  h2 {{
    font-family: "SimHei", "Times New Roman", sans-serif;
    font-size: 11.2pt;
    font-weight: bold;
    color: #000000;
    margin: 12px 0 5px 0;
    line-height: 1.3;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-family: "SimHei", "Times New Roman", sans-serif;
    font-size: 9.6pt;
    font-weight: bold;
    color: #000000;
    margin: 8px 0 3px 0;
    line-height: 1.3;
    break-after: avoid;
    page-break-after: avoid;
  }}

  /* Prose */
  p {{
    margin: 0 0 4.5px 0;
    text-indent: 2em;
    text-align: justify;
    orphans: 2;
    widows: 2;
  }}
  p.noindent {{ text-indent: 0; }}
  .sym {{
    font-family: "Times New Roman", "Cambria Math", "SimSun", serif;
  }}
  .vec {{
    font-family: "Times New Roman", serif;
    font-weight: bold;
    font-style: normal;
  }}
  .code-id {{
    font-family: "Times New Roman", serif;
    font-style: italic;
  }}
  .mono {{
    font-family: Consolas, "Times New Roman", monospace;
    font-size: 8.3pt;
  }}

  /* Displayed equations */
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5.5px 0;
    padding: 2px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-family: "Times New Roman", "Cambria Math", "SimSun", serif;
    font-size: 9.2pt;
    line-height: 1.80;
    color: #000000;
  }}
  .eq-num {{
    width: 34px;
    text-align: right;
    font-family: "Times New Roman", serif;
    font-size: 9.0pt;
    color: #111111;
    flex-shrink: 0;
  }}
  .eq-gap {{ display: inline-block; width: 1.35em; }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 1.5px;
    font-size: 86%;
    line-height: 1.08;
  }}
  .frac .num {{
    border-bottom: 0.6pt solid #111111;
    padding: 0 2.5px 0.8px 2.5px;
  }}
  .frac .den {{
    padding: 0.8px 2.5px 0 2.5px;
  }}
  .sqrt {{ white-space: nowrap; }}
  .sqrt .rad {{
    border-top: 0.6pt solid #111111;
    padding: 0 1.5px 0 1px;
  }}

  /* Three-line tables (三线表) */
  .tbl-wrap {{
    margin: 7px 0 8px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .tbl-cap {{
    text-align: center;
    font-family: "SimHei", "Times New Roman", sans-serif;
    font-size: 8.5pt;
    font-weight: bold;
    color: #000000;
    margin-bottom: 3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.0pt;
    line-height: 1.36;
    border-top: 1.4pt solid #111111;
    border-bottom: 1.4pt solid #111111;
  }}
  thead th {{
    font-family: "SimHei", "Times New Roman", sans-serif;
    font-weight: bold;
    text-align: center;
    padding: 4px 4px;
    border-bottom: 0.75pt solid #111111;
    color: #000000;
    background: #FFFFFF;
  }}
  tbody td {{
    padding: 3.6px 4.5px;
    border: none;
    vertical-align: middle;
    color: #111111;
    text-align: left;
  }}
  tbody td.c {{ text-align: center; }}
  tbody td.r {{ text-align: right; }}
  tbody td.nowrap {{ white-space: nowrap; }}
  .tbl-note {{
    font-size: 7.6pt;
    color: #333333;
    margin-top: 2.5px;
    text-align: left;
    text-indent: 0;
  }}

  /* Figures */
  .fig-wrap {{
    margin: 7px 0 8px 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .fig-wrap img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .diag-svg {{
    display: block;
    width: 100%;
    height: auto;
    margin: 0 auto;
  }}
  .fig-cap {{
    text-align: center;
    font-family: "SimSun", "Times New Roman", serif;
    font-size: 8.2pt;
    line-height: 1.38;
    color: #111111;
    margin-top: 3.5px;
    padding: 0 8px;
  }}
  .fig-cap b {{
    font-family: "SimHei", "Times New Roman", sans-serif;
    font-weight: bold;
  }}
  .subfig-label {{
    font-family: "SimSun", "Times New Roman", serif;
    font-size: 8.0pt;
    color: #111111;
    margin-top: 2px;
    margin-bottom: 4px;
    text-align: center;
  }}

  /* 5-terrain layout: 3 on top, 2 centered below */
  .t-row-3 {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 7px;
    margin-bottom: 5px;
  }}
  .t-row-2 {{
    display: grid;
    grid-template-columns: repeat(2, 33%);
    justify-content: center;
    gap: 7px;
  }}
  .t-cell img {{
    width: 100%;
    height: 104px;
    object-fit: cover;
    display: block;
    border: 0.5pt solid #888888;
  }}

  /* Two-column figures */
  .two-fig {{
    display: flex;
    gap: 10px;
    align-items: flex-end;
    justify-content: center;
  }}
  .two-fig > div {{
    flex: 1;
    min-width: 0;
  }}
  .two-fig img {{
    width: 100%;
    height: auto;
    display: block;
  }}

  /* Image height caps for balanced density */
  .img-utm {{ max-height: 76mm; width: auto !important; }}
  .img-exp {{ max-height: 78mm; width: auto !important; }}
  .img-proof {{ max-height: 102mm; width: auto !important; }}
  .img-route {{ max-height: 92mm; width: auto !important; }}
  .img-rtf {{ max-height: 60mm; width: auto !important; }}
  .img-tv4 {{ max-height: 112mm; width: auto !important; }}

  /* References */
  .refs {{
    margin-top: 4px;
    font-size: 8.0pt;
    line-height: 1.44;
  }}
  .ref-item {{
    display: flex;
    align-items: flex-start;
    margin-bottom: 2.2px;
    text-align: justify;
  }}
  .ref-idx {{
    width: 24px;
    flex-shrink: 0;
    font-family: "Times New Roman", serif;
  }}
  .ref-text {{
    flex: 1;
    font-family: "Times New Roman", "SimSun", serif;
  }}
</style>
</head>
<body>

<!-- ==================== TITLE & ABSTRACT ==================== -->
<div class="title-block">
  <h1 class="paper-title">PA12 刚柔耦合机器人多物理仿真建模与多地形接触交互方法</h1>
  <div class="paper-en-title">Multi-Physics Modeling and Multi-Terrain Contact Interaction Method for a PA12 Rigid-Flex Coupled Robot</div>
  <div class="paper-author">技术说明文档（serpworm + flexgraph 自研 GPU 仿真平台）</div>
  <div class="paper-meta">对应机型：integrated_head_v2 六节十二端板样机　　校验依据：源码核查与闭环实测日志</div>
</div>

<div class="abstract-block">
  <p><span class="abs-label">摘　要：</span>面向配备 48 根 0.22 mm 预弯 65Mn 弹簧钢片与单向棘轮轮组的六节刚柔耦合蠕动机器人，本文阐述基于自研 GPU 多物理仿真平台（<span class="mono">serpworm + flexgraph</span>，运行时不依赖外部刚体或软体引擎）的本体建模、可变形地形求解与双向接触交互方法。在本体侧，建立考虑 Kirchhoff-Love 平面应变与 Vlasov 扭转修正的共旋三维梁有限元模型，并利用 48 根钢片互不直连的链状拓扑执行并行块三对角 Thomas 消元，将 2 088 阶全局线性方程组无损凝聚为 72 阶端板 Schur 补求解；单节压缩（<i>R</i><sup>2</sup> = 0.99986，RMSE = 0.138 N）与双拉绳光学标定均与实测高度一致。同机跨引擎对比表明，本文平台在薄钢片大刚度各向异性（5 289:1）、闭环 40 N 约束及极端软刚质量比（0.5×～10×）下保持数值稳定与机器精度动量守恒，且 GPU 批量吞吐较 MuJoCo 4.1（16 线程）与 PyBullet（单线程）分别提升 3.78×～35.0× 与 286.7×～2 955×。在地形与接触侧，验证层关闭刚性支撑平面，采用移动最小二乘物质点法（MLS-MPM）、空间哈希离散元法（DEM）以及 Cosserat 柔杆耦合 Bekker-Wong 底土模型描述沙、土、泥、碎石与草地，经无机器人纯介质动态试验与 2 ms 分区交错冲量耦合验证（五地形支承反力相对误差 0.19%～1.02%）；训练与在线辨识层建立各向异性棘轮接触斑模型（ARPC），显式耦合弹塑性车辙迟滞、Stribeck 摩擦跃变与刷毛记忆锚定。本文同时客观说明计算域边界、分区耦合限幅及多保真分工等工程近似。</p>
  <p><span class="abs-label">关键词：</span>刚柔耦合机器人；共旋三维梁；Schur 补凝聚；可变形地形；MLS-MPM；离散元法；接触力学</p>
</div>

<!-- ==================== SECTION 1 ==================== -->
<h2>1　引　言</h2>

<p>融合蛇形偏航摆动与蚯蚓轴向蠕动的多体节刚柔耦合机器人在松散沙地、湿黏土壤、碎石滩与植被草地等非结构化地形中具有较好的通过潜力。本文研究对象为 PA12 一体化头架六节样机（总质量对应重力 36.76 N），其相邻刚性端板通过 48 根宽 20 mm、厚 0.22 mm 的预弯 65Mn 弹簧钢片柔性连接，底部安装 12 个单向棘轮轮与 2 个前置 CY-15A 万向牛眼轮。此类系统的力学仿真同时面临三方面难点：一是薄宽钢片宽厚比达 91:1，在 45 mm 压缩行程下呈现强几何非线性软化，常规刚体模型难以刻画，而三维实体四面体网格易引发剪切锁死；二是机器人与颗粒、砾石或草叶之间存在显著沉陷、塑性留辙、滚动拨移与回弹，静态刚性高度图无法再现真实相互作用；三是强化学习训练与在线动力学参数辨识要求高并行吞吐，与高分辨率颗粒介质求解耗时存在固有矛盾。</p>

<p>既有仿真路线各有侧重。以 Isaac Lab 与 MuJoCo 为代表的刚体学习引擎基于速度级线性互补约束或软约束凸优化处理刚性平面接触，并行效率高，但原生不支持薄钢片大变形、可变形土体与单向棘轮零速锚定。以增量势接触 IPC<sup>[1]</sup> 与可微投影动力学 DiffPD<sup>[2]</sup> 为代表的软体引擎在防穿透与大变形精度方面表现突出，但 IPC 单步求解开销较高，且上述软体框架普遍缺乏松散土、离散碎石与活体植被本构。多体软件与颗粒软件联合仿真能够较真实地再现车辙与颗粒流，但单次数秒工况通常需耗费数十分钟。传统的阻力理论（RFT）将切向力简化为速度线性阻尼，忽略静摩擦锁死与法向沉陷，难以反映棘轮锚定机理。表 1 对四类代表方案与本文平台的技术特征进行了比较。</p>

<div class="tbl-wrap">
  <div class="tbl-cap">表 1　典型机器人仿真方案与本文自研平台技术特征对比</div>
  <table>
    <thead>
      <tr>
        <th style="width:18%">仿真范式</th>
        <th style="width:26%">接触求解底层机制</th>
        <th style="width:20%">主要优势</th>
        <th style="width:36%">针对本文研究对象的局限及本文处理方式</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="nowrap">刚体 RL 引擎<br/>(Isaac Lab / MuJoCo)</td>
        <td>速度级 LCP 约束或软约束凸优化；地面为刚性高度图</td>
        <td>大规模并行吞吐高，适于刚体步态学习</td>
        <td>难以描述 0.22 mm 薄钢片大变形及土体留辙、砾石拨移与草叶回弹；本文以共旋梁与 ARPC 补齐。</td>
      </tr>
      <tr>
        <td class="nowrap">精确软体引擎<br/>(IPC / DiffPD / SOFA)</td>
        <td>对数势垒连续碰撞检测<sup>[1]</sup>或投影势能优化<sup>[2]</sup></td>
        <td>大变形精度高，防穿模严格且支持求导</td>
        <td>IPC 计算耗时偏高，且缺乏颗粒土、碎石及棘轮接触模型；本文采用 GPU 融合共旋梁与 Schur 补加速。</td>
      </tr>
      <tr>
        <td class="nowrap">工程联合仿真<br/>(Adams+EDEM 等)</td>
        <td>多体求解器与 DEM/MPM 求解器分区交错传力</td>
        <td>车辙演化与颗粒流涌现真实度高</td>
        <td>跨进程通信与高步数导致耗时过长；本文将介质内核原生编译至 GPU，5 s 全介质仿真约 4 min。</td>
      </tr>
      <tr>
        <td class="nowrap">简化阻力理论<br/>(RFT)</td>
        <td>切向反力近似为与滑移速度成正比的线性阻尼</td>
        <td>解析形式简洁，便于初步规律分析</td>
        <td>零速无法静摩擦锚定，缺失法向沉陷与车辙侧壁阻力；本文 ARPC 引入刷毛记忆与 Stribeck 曲线。</td>
      </tr>
    </tbody>
  </table>
</div>

<p>为此，本文在自研 GPU 平台（<span class="mono">serpworm + flexgraph</span>）上建立图 1 所示的双层多保真架构。该平台将刚柔本体内核、五类地形介质求解器、ARPC 隐式轮地接触模型与 GPU 光线追踪物理渲染器统一在同一代码体系内，运行时零外部物理引擎或三维渲染工具依赖。左支服务物理定律与全介质闭环验证，右支服务大规模强化学习训练与在线动力学更新，两支通过标准岩土与力学试验参数标定实现衔接。</p>

<div class="fig-wrap">
  {_svg_platform_arch()}
  <div class="fig-cap"><b>图 1</b>　多保真刚柔耦合仿真与控制闭环平台结构框图</div>
</div>

<!-- ==================== SECTION 2 ==================== -->
<h2>2　刚柔耦合机器人本体建模与求解</h2>

<h3>2.1　共旋三维梁离散与薄带刚度修正</h3>

<p>样机每个体节由 8 根周向分布的预弯 65Mn 弹簧钢片连接前后两块 PA12 端板（全机共 6 节、12 块端板、48 根钢片）。若对厚度仅 0.22 mm、宽度 20 mm 的钢片直接划分三维实体四面体网格，在保证单元纵横比以避免剪切锁死的前提下，全机自由度将急剧膨胀至数百万量级。因此，本文在 <span class="mono">gpu_core.py</span> 中沿每根钢片弧长均匀划分 8 个共旋三维梁单元，全机共形成 384 个梁单元与 336 个内部柔体节点（每节点 3 个平动与 3 个转动自由度）。针对宽厚比 91:1 的薄带几何特征，截面弯曲刚度引入 Kirchhoff-Love 平面应变模量修正 <span class="sym"><i>E<sub>y</sub></i> = <i>E</i> / (1 − <i>ν</i><sup>2</sup>)</span>，扭转惯性矩采用约束翘曲 Vlasov 有效值 <span class="sym"><i>J</i><sub>eff</sub></span>。</p>

<p>为消除大刚体转动造成的虚假应变，每个隐式时间步内对任意梁单元 <span class="sym"><i>e</i></span> 构建跟随其样条中点运动的随动参考架 <span class="sym"><b>r</b><sub><i>e</i></sub></span>（对应旋转矩阵 <span class="sym"><b>R</b><sub><i>r</i></sub></span> 与中点位置 <span class="sym"><b>c</b><sub><i>e</i></sub></span>）。在随动系内度量两端节点相对于无应力预弯构型 <span class="sym"><b>u</b><sub><i>e</i>,rest</sub></span> 的局部小变形，进而计算世界坐标系下的单元弹性内力、切线刚度矩阵与一致质量矩阵：</p>

<div class="eq-row">
  <div class="eq-body">
    <b>u</b><sub><i>e</i></sub> = [<b>R</b><sub><i>r</i></sub><sup>T</sup>(<b>p</b><sub><i>k</i></sub> − <b>c</b><sub><i>e</i></sub>), &nbsp; log(<b>r</b><sub><i>e</i></sub><sup>−1</sup> ⊗ <b>q</b><sub><i>k</i></sub>)]<sub><i>k</i>=0,1</sub>, <span class="eq-gap"></span>
    Δ<b>u</b><sub><i>e</i></sub> = <b>u</b><sub><i>e</i></sub> − <b>u</b><sub><i>e</i>,rest</sub>, <span class="eq-gap"></span>
    <b>f</b><sub><i>e</i>,world</sub> = −<b>T</b><sub><i>e</i></sub><sup>T</sup><b>K</b><sub><i>e</i></sub>Δ<b>u</b><sub><i>e</i></sub>, <span class="eq-gap"></span>
    <b>K</b><sub><i>e</i>,world</sub> = <b>T</b><sub><i>e</i></sub><sup>T</sup><b>K</b><sub><i>e</i></sub><b>T</b><sub><i>e</i></sub>
  </div>
  <div class="eq-num">(1)</div>
</div>

<p class="noindent">式中：<span class="sym"><b>p</b><sub><i>k</i></sub></span> 和 <span class="sym"><b>q</b><sub><i>k</i></sub></span> 分别为单元两端节点的位置向量与姿态四元数；变换雅可比 <span class="sym"><b>T</b><sub><i>e</i></sub></span> 包含偏心夹持臂产生的斜对称耦合项 <span class="sym">−<b>R</b><sub><i>r</i></sub><sup>T</sup>[<b>d</b><sub>offset</sub>]<sub>×</sub></span>，使夹具孔位力矩与钢片弹性内力保持严格一致。一致质量阵同样经 <span class="sym"><b>M</b><sub><i>e</i>,world</sub> = <b>T</b><sub><i>e</i></sub><sup>T</sup><b>M</b><sub><i>e</i></sub><b>T</b><sub><i>e</i></sub></span> 转换至世界系。当整根钢片承受 45 mm 大行程轴向压缩时，大变形分摊至 8 个短单元后仍满足局部小应变条件。</p>

<h3>2.2　并行块三对角 Thomas 消元与 Schur 补凝聚</h3>

<p>常规有限元求解器需组装全部 336 个内部节点与 12 块端板对应的 2 088×2 088 全局稀疏矩阵。观察本体拓扑可知，48 根钢片彼此互不直接相连，仅两端固支在刚性端板上。因此，在 <span class="sym">Δ<i>t</i> = 0.5 ms</span> 的隐式欧拉步内，可将线性方程组按“内部柔体节点 <span class="sym"><i>I</i></span>—端板 <span class="sym"><i>P</i></span>”分块并执行精确消元：</p>

<div class="eq-row">
  <div class="eq-body">
    (<b>A</b><sub><i>PP</i></sub> − <b>A</b><sub><i>PI</i></sub><b>A</b><sub><i>II</i></sub><sup>−1</sup><b>A</b><sub><i>IP</i></sub>) Δ<b>v</b><sub><i>P</i></sub> = <b>b</b><sub><i>P</i></sub> − <b>A</b><sub><i>PI</i></sub><b>A</b><sub><i>II</i></sub><sup>−1</sup><b>b</b><sub><i>I</i></sub>, <span class="eq-gap"></span>
    Δ<b>v</b><sub><i>I</i></sub> = <b>A</b><sub><i>II</i></sub><sup>−1</sup>(<b>b</b><sub><i>I</i></sub> − <b>A</b><sub><i>IP</i></sub>Δ<b>v</b><sub><i>P</i></sub>)
  </div>
  <div class="eq-num">(2)</div>
</div>

<p class="noindent">式中：<span class="sym"><b>A</b><sub><i>II</i></sub></span> 为由 48 个相互独立的 42×42 块三对角子矩阵（7 个内节点 × 6 自由度）构成的块对角阵。GPU 线程并行对 48 根钢片执行块三对角 Thomas 前向消元，仅需求解规模为 72×72 的端板 Schur 补方程（叠加绳驱、偏航伺服与 ARPC 接触切线刚度），随后精确回代得出全部 336 个内部节点的速度增量。该凝聚过程在代数上与全矩阵求解等价，无模态截断误差。图 2 给出共旋分解与 Schur 补凝聚原理，表 2 汇总本体关键参数。</p>

<div class="fig-wrap">
  {_svg_corotational_schur()}
  <div class="fig-cap"><b>图 2</b>　共旋三维梁单元随动参考架分解与并行块三对角 Schur 补凝聚示意图</div>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap">表 2　PA12 六节样机（integrated_head_v2）关键结构与驱动参数</div>
  <table>
    <thead>
      <tr>
        <th style="width:18%">参数类别</th>
        <th style="width:26%">参数名称</th>
        <th style="width:26%">设定值</th>
        <th style="width:30%">建模说明</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="c" rowspan="3">本体与质量</td>
        <td>体节 / 端板 / 钢片数量</td>
        <td class="c">6 / 12 / 48</td>
        <td>配 12 个单向棘轮轮与 2 个前置牛眼轮</td>
      </tr>
      <tr>
        <td>端板质量分布</td>
        <td class="c nowrap">尾0.48 / 中0.24 / 头0.68 kg</td>
        <td>整机总重力 36.76 N（含雷达与电池偏心矩）</td>
      </tr>
      <tr>
        <td>65Mn 钢片几何</td>
        <td class="c">宽 20 mm × 厚 0.22 mm</td>
        <td>弦长 86.0 mm，无应力预弯弓高 23.7 mm</td>
      </tr>
      <tr>
        <td class="c" rowspan="3">离散与驱动</td>
        <td>梁离散与积分步长</td>
        <td class="c">8 单元/片，Δ<i>t</i> = 0.5 ms</td>
        <td>384 单元、336 内节点，每耦合周期 4 步</td>
      </tr>
      <tr>
        <td>拉绳舵机配置</td>
        <td class="c">12 路，限扭 2.5 N·m</td>
        <td>曲柄半径 23.5 mm，导孔距 35.0 mm</td>
      </tr>
      <tr>
        <td>偏航伺服配置</td>
        <td class="c">5 路，限扭 2.0 N·m</td>
        <td>比例刚度 <i>K<sub>p</sub></i> = 12 N·m/rad</td>
      </tr>
    </tbody>
  </table>
</div>

<h3>2.3　本体刚柔特性实验标定</h3>

<p>为避免钢片弹性与绳驱行程参数偏离物理样机，本文分别开展单节样机万能试验机 45.0 mm 轴向压缩试验（5 次加载-卸载循环）以及光学平台双通道激光位移测距拉绳试验（包含双侧对称、单左差动、单右差动三种驱动模式）。对比图与定量结果如图 3 与表 3 所示。</p>

<div class="fig-wrap">
  <img src="{utm_uri}" class="img-utm" alt="万能试验机轴向压缩实测与仿真对比"/>
  <div class="subfig-label">(a) 万能试验机 45.0 mm 轴向压缩实测与共旋三维梁仿真对比</div>
  <img src="{exp_uri}" class="img-exp" alt="光学平台双拉绳三模式实验与仿真对比"/>
  <div class="subfig-label">(b) 光学平台双拉绳三模式大变形实测与仿真对照（实验 126～128）</div>
  <div class="fig-cap"><b>图 3</b>　单节刚柔样机力学特性实验标定结果</div>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap">表 3　单节样机实验实测与共旋三维梁仿真定量对比</div>
  <table>
    <thead>
      <tr>
        <th style="width:19%">试验项目</th>
        <th style="width:21%">加载 / 驱动条件</th>
        <th style="width:27%">物理样机实测值</th>
        <th style="width:23%">共旋梁仿真值</th>
        <th style="width:10%">偏差</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="nowrap">轴向大变形压缩</td>
        <td class="c">45.0 mm（5 循环）</td>
        <td class="c">峰值 42.7 N（1.92→0.77 N/mm）</td>
        <td class="c">峰值 42.7 N（<i>t</i> = 0.22 mm）</td>
        <td class="c">0.0%</td>
      </tr>
      <tr>
        <td class="nowrap">实验 128（双侧）</td>
        <td class="c">左右双通道等量收绳</td>
        <td class="c">中心 36.8 mm（37.2 / 36.4）</td>
        <td class="c">中心 37.2 mm（+0.0°）</td>
        <td class="c">0.4 mm</td>
      </tr>
      <tr>
        <td class="nowrap">实验 127（左侧）</td>
        <td class="c">左侧主收绳差动</td>
        <td class="c">中心 23.9 mm（12.8 / 35.1）</td>
        <td class="c">中心 23.8 mm（+18.2°）</td>
        <td class="c">0.1 mm</td>
      </tr>
      <tr>
        <td class="nowrap">实验 126（右侧）</td>
        <td class="c">右侧主收绳差动</td>
        <td class="c">中心 24.2 mm（35.2 / 13.2）</td>
        <td class="c">中心 23.8 mm（−18.2°）</td>
        <td class="c">0.4 mm</td>
      </tr>
    </tbody>
  </table>
  <div class="tbl-note">注：若采用未标定旧默认厚度 <i>t</i> = 0.15 mm，45.0 mm 压缩峰值仅 6.1 N（偏差约 7 倍）；括号内左右数值分别为 Ch1 与 Ch2 激光测距位移（mm）。</div>
</div>

<p>结果表明，修正真实钢片厚度 <i>t</i> = 0.22 mm 后，模型准确复现了峰值载荷以及预弯拱形屈曲后的切线刚度软化趋势（1.92 N/mm 降至 0.77 N/mm）；三模式双拉绳大变形位移误差不超过 0.4 mm，且左右差动对称性良好。本体刚柔响应经过实测锚定，为后续多地形接触反力验证奠定了基础。</p>

<!-- ==================== SECTION 3 ==================== -->
<h2>3　可变形非结构化地形介质建模</h2>

<p>平台在 <span class="mono">granular_gpu.py</span> 与 <span class="mono">grass_gpu.py</span> 中通过原生 NVRTC 编译实现了三套独立 GPU 介质求解器，覆盖干沙、湿黏土、饱和泥地、三维碎石滩与弹性草地五类地形。上述介质分别对应连续颗粒弹塑性流变、离散刚体块体滚动碰撞以及细长柔杆—根系土分层耦合三类力学机制。</p>

<h3>3.1　沙、土、泥连续介质：3D MLS-MPM 与 Drucker-Prager 本构</h3>

<p>干沙、湿黏土与饱和泥地同时具有固体承载与塑性流动特性。依据 Klár 等<sup>[3]</sup>提出的粒状材料弹塑性理论与 Hu 等<sup>[4]</sup>的移动最小二乘物质点法（MLS-MPM），每种土体在活跃域内布置 672 144 个拉格朗日粒子，背景欧拉网格间距设为 Δ<i>x</i> = 12.5 mm。每个粒子携带质量 <span class="sym"><i>m<sub>p</sub></i></span>、初始体积 <span class="sym"><i>V</i><sub>0</sub></span>、仿射速度梯度 <span class="sym"><b>C</b><sub><i>p</i></sub></span>、变形梯度 <span class="sym"><b>F</b><sub><i>p</i></sub></span> 与塑性体积应变历史 <span class="sym"><i>v<sub>c</sub></i></span>。每个子步内，先更新试算变形梯度并做奇异值分解以提取 Hencky 对数应变：</p>

<div class="eq-row">
  <div class="eq-body">
    <b>F</b><sup>tr</sup> = (<b>I</b> + Δ<i>t</i><sub>sub</sub><b>C</b><sub><i>p</i></sub>)<b>F</b><sub><i>p</i></sub> = <b>U</b><b>Σ</b><b>V</b><sup>T</sup>, <span class="eq-gap"></span>
    <b>ε</b> = ln(<b>Σ</b>), <span class="eq-gap"></span>
    <b>ε</b><sub>dev</sub> = <b>ε</b> − {_frac('tr(<b>ε</b>)', '3')}<b>1</b>
  </div>
  <div class="eq-num">(3)</div>
</div>

<p class="noindent">随后按含黏聚项的 Drucker-Prager 屈服面对超额偏应变或拉张体应变执行回映修正得塑性后弹性对数应变 <span class="sym"><b>ε</b><sup>p</sup></span>，并重构 Kirchhoff 应力张量 <span class="sym"><b>τ</b></span>：</p>

<div class="eq-row">
  <div class="eq-body">
    ‖<b>ε</b><sub>dev</sub>‖ + <i>k</i><sub>vol</sub><i>α</i><sub>dp</sub>(tr(<b>ε</b>) − <i>c<sub>ε</sub></i>) ≤ 0, <span class="eq-gap"></span>
    <i>c<sub>ε</sub></i> = {_frac('<i>c</i>', '<i>K</i> tan<i>φ</i>')}, <span class="eq-gap"></span>
    <b>τ</b> = <b>U</b> · diag(2<i>μ</i><b>ε</b><sup>p</sup> + <i>λ</i> tr(<b>ε</b><sup>p</sup>)<b>1</b>) · <b>U</b><sup>T</sup>
  </div>
  <div class="eq-num">(4)</div>
</div>

<p class="noindent">其中 <span class="sym"><i>μ</i></span>、<span class="sym"><i>λ</i></span> 与 <span class="sym"><i>K</i></span> 分别为由杨氏模量 <span class="sym"><i>E</i></span> 和泊松比 <span class="sym"><i>ν</i></span> 确定的剪切、拉梅及体积模量，<span class="sym"><i>c</i></span> 为黏聚力，<span class="sym"><i>φ</i></span> 为内摩擦角。最后通过 MLS-MPM 仿射动量映射矩阵 <span class="sym"><b>A</b><sub><i>p</i></sub></span> 将应力与动量散射至背景网格（P2G），在网格层施加重力、边界面约束及机器人耦合冲量后回插更新粒子速度与位置（G2P）：</p>

<div class="eq-row">
  <div class="eq-body">
    <b>A</b><sub><i>p</i></sub> = −{_frac('4 Δ<i>t</i><sub>sub</sub> <i>V</i><sub>0</sub>', 'Δ<i>x</i><sup>2</sup>')}<b>τ</b> + <i>m<sub>p</sub></i><b>C</b><sub><i>p</i></sub>
  </div>
  <div class="eq-num">(5)</div>
</div>

<p>同一套求解器通过调整 <span class="sym"><i>E</i></span>、<span class="sym"><i>ν</i></span>、<span class="sym"><i>φ</i></span>、<span class="sym"><i>c</i></span> 及耦合子步数即可分化出干沙、湿黏土与饱和泥地三类力学特征，具体参数如表 4 所示。干沙黏聚力为零，剪切后易于崩塌流散；湿黏土与饱和泥地具有显著黏聚项，碾压后可形成稳定凹陷车辙并伴随较高阻尼拖曳。</p>

<div class="tbl-wrap">
  <div class="tbl-cap">表 4　三类连续介质地形的 MLS-MPM 本构与时间积分参数</div>
  <table>
    <thead>
      <tr>
        <th style="width:15%">土体类型</th>
        <th style="width:11%">粒子数</th>
        <th style="width:13%">密度 <i>ρ</i><br/>(kg/m<sup>3</sup>)</th>
        <th style="width:12%">模量 <i>E</i><br/>(kPa)</th>
        <th style="width:9%">泊松比<br/><i>ν</i></th>
        <th style="width:10%">内摩擦角<br/><i>φ</i></th>
        <th style="width:10%">黏聚力 <i>c</i><br/>(Pa)</th>
        <th style="width:9%">子步数<br/>(/2 ms)</th>
        <th style="width:11%">变形特征</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="c nowrap">干燥松散沙地</td>
        <td class="c">672 144</td>
        <td class="c">1 650</td>
        <td class="c">450</td>
        <td class="c">0.28</td>
        <td class="c">35°</td>
        <td class="c">0</td>
        <td class="c">12</td>
        <td class="c">无黏塑流</td>
      </tr>
      <tr>
        <td class="c nowrap">湿润黏性土壤</td>
        <td class="c">672 144</td>
        <td class="c">1 850</td>
        <td class="c">130</td>
        <td class="c">0.33</td>
        <td class="c">23°</td>
        <td class="c">600</td>
        <td class="c">10</td>
        <td class="c">留辙保形</td>
      </tr>
      <tr>
        <td class="c nowrap">饱和粘塑性泥地</td>
        <td class="c">672 144</td>
        <td class="c">1 720</td>
        <td class="c">78</td>
        <td class="c">0.40</td>
        <td class="c">14°</td>
        <td class="c">680</td>
        <td class="c">14</td>
        <td class="c">软陷粘滞</td>
      </tr>
    </tbody>
  </table>
</div>

<h3>3.2　三维碎石滩：GPU 空间哈希离散元法（DEM）</h3>

<p>当颗粒粒径与轮宽处于同一量级时，连续介质假设失效。平台在碎石滩工况采用空间哈希 GPU 离散元求解器，在活跃域内生成 16 248 颗双层交错堆叠的多分散球形砾石（半径 6.2～8.2 mm，密度 2 600 kg/m<sup>3</sup>，模量 2.4 MPa，颗粒间摩擦系数 <span class="sym"><i>μ<sub>pp</sub></i> = 0.86</span>，滚动阻力系数 <span class="sym"><i>μ</i><sub>roll</sub> = 0.60</span>，恢复系数 <span class="sym"><i>e</i> = 0.22</span>，每个 2 ms 耦合周期细分 18 个子步）。每颗砾石独立维护三维位置、线速度、姿态四元数与角速度，采用无锁原子链表执行 27 邻域单元检索，并结合 Hertz-Mindlin 接触力与 Ai 等<sup>[5]</sup>评估的 Type-C 滚动阻力矩模型计算颗粒间碰撞交互：</p>

<div class="eq-row">
  <div class="eq-body">
    <i>F<sub>n</sub></i> = max(0, &nbsp; {_frac('4', '3')}<i>E</i><sup>*</sup>{_sqrt('<i>R</i><sup>*</sup><i>δ</i>')} · <i>δ</i> − <i>c<sub>n</sub>v<sub>n</sub></i>), <span class="eq-gap"></span>
    <i>F<sub>t</sub></i> = min(<i>μ<sub>pp</sub>F<sub>n</sub></i>, &nbsp; <i>g<sub>t</sub></i>‖<b>v</b><sub><i>t</i></sub>‖), <span class="eq-gap"></span>
    <i>τ</i><sub>roll</sub> ≤ <i>μ</i><sub>roll</sub><i>R</i><sup>*</sup><i>F<sub>n</sub></i>
  </div>
  <div class="eq-num">(6)</div>
</div>

<p class="noindent">式中：<span class="sym"><i>R</i><sup>*</sup> = <i>R<sub>i</sub>R<sub>j</sub></i> / (<i>R<sub>i</sub></i> + <i>R<sub>j</sub></i>)</span> 为等效曲率半径；<span class="sym"><i>E</i><sup>*</sup></span> 为等效弹性模量；法向阻尼系数 <span class="sym"><i>c<sub>n</sub></i></span> 由恢复系数解析映射得到。成对作用力在施加对称 CFL 限幅时严格保持等大反向关系 <span class="sym"><b>F</b><sub><i>ij</i></sub> = −<b>F</b><sub><i>ji</i></sub></span>。</p>

<h3>3.3　弹性植被草地：Cosserat 柔杆与 Bekker-Wong 根系底土</h3>

<p>草地求解器采用双层结构。上层布置 10 200 株四段三维 Cosserat 不可伸长柔杆（株长 56～92 mm，叶宽 3.5～5.0 mm，抗弯刚度 <span class="sym"><i>EI</i> = 3.0～6.0 μN·m<sup>2</sup></span>），利用无奇异 <span class="sym"><i>S</i><sup>2</sup></span> 单位方向向量指数映射更新姿态以消除轴向伸长伪影。为使有限段数离散杆准确逼近连续弹性曲线，根部铰链与内部铰链刚度引入中点离散校准系数 <span class="sym"><i>η<sub>M</sub></i></span>：</p>

<div class="eq-row">
  <div class="eq-body">
    <i>η<sub>M</sub></i> = 1 + {_frac('1', '2<i>M</i><sup>2</sup>')}, <span class="eq-gap"></span>
    <i>k</i><sub>0</sub> = {_frac('2<i>η<sub>M</sub>EI</i>', '<i>l</i>')}, <span class="eq-gap"></span>
    <i>k<sub>j</sub></i> = {_frac('<i>η<sub>M</sub>EI</i>', '<i>l</i>')} &nbsp;(<i>j</i> = 1,…,<i>M</i>−1)
  </div>
  <div class="eq-num">(7)</div>
</div>

<p class="noindent">式中：<span class="sym"><i>M</i> = 4</span> 为单株草叶分段数，<span class="sym"><i>l</i></span> 为单段长度。草叶与机器人代理体碰撞时产生的接触反力经虚功原理折算为关节弯矩驱动叶片倒伏，卸载后由弹性恢复力矩驱动回弹。下层根系腐殖土采用 340×114 二维网格，依据 Bekker 承压沉陷理论<sup>[6]</sup>计算法向支撑反力（取 <span class="sym"><i>k</i><sub>bw</sub> = 1.6×10<sup>6</sup></span>，<span class="sym"><i>n</i> = 0.85</span>，每个 2 ms 耦合周期细分 8 个子步）：</p>

<div class="eq-row">
  <div class="eq-body">
    <i>F<sub>n</sub></i> = max(0, &nbsp; (<i>k</i><sub>bw</sub><i>δ<sup>n</sup></i> − <i>c</i><sub>soil</sub><i>v<sub>n</sub></i>) Δ<i>A</i>)
  </div>
  <div class="eq-num">(8)</div>
</div>

<p class="noindent">并叠加浅层塑性压痕记忆与黏弹性恢复项以承托整机 36.76 N 自重。</p>

<!-- ==================== SECTION 4 ==================== -->
<h2>4　本体—地面双向接触交互与多保真建模</h2>

<h3>4.1　2 ms 分区交错双向冲量耦合（高保真层）</h3>

<p>在高保真介质验证工况下，系统彻底关闭底层的刚性支撑平面（<span class="mono">ground_contact = False</span>）。由于直接用精密 CAD 三角网格与数十万粒子逐帧求交效率低下且法线噪声较大，<span class="mono">integrated_head_v2.py</span> 每 2 ms 从实时梁节点状态动态提取两类紧凑几何代理体：一是 14 个带圆弧胎面的有向包围盒（OBB），包含 12 个挂接于各体节钢片下腹中点的单向棘轮轮毂与 2 个固连于头部支架下的 CY-15A 万向牛眼轮；二是 192 段柔性钢片胶囊体（48 根钢片各沿弧长均匀切为 4 段，包络半径 4 mm），防止大变形压扁或砾石穿刺时钢片腹部穿透介质。耦合闭环流程如图 4 所示。</p>

<div class="fig-wrap">
  {_svg_coupling_loop()}
  <div class="fig-cap"><b>图 4</b>　2 ms 耦合周期内的分区交错双向冲量闭环流程</div>
</div>

<p>对任意接触点 <span class="sym"><i>i</i></span>（MPM 网格节点、DEM 砾石或草地节点）与对应机器人代理体 <span class="sym"><i>b</i></span>，记穿透深度 <span class="sym"><i>δ</i> &gt; 0</span>，单位外法向向量 <span class="sym"><b>n</b></span>，相对速度 <span class="sym"><b>v</b><sub>rel</sub></span>，折合质量 <span class="sym"><i>m</i><sub>eff</sub> = (<i>m<sub>i</sub></i><sup>−1</sup> + <i>m<sub>b</sub></i><sup>−1</sup>)<sup>−1</sup></span>。法向采用非粘附单边冲量，切向引入各向异性不对称库仑摩擦锥以刻画单向棘轮轮“前滚自由、后退锚定”特性，并按牛顿第三定律向两侧施加等大反向冲量：</p>

<div class="eq-row">
  <div class="eq-body">
    <i>J<sub>n</sub></i> = max(0, &nbsp; <i>m</i><sub>eff</sub>[max(<i>v</i><sub>bias</sub>, −<i>ev<sub>n</sub></i>) − <i>v<sub>n</sub></i>]), <span class="eq-gap"></span>
    <i>μ<sub>x</sub></i> = {{ <i>μ</i><sub>fwd</sub> ∈ [0.005, 0.015] (前滚), &nbsp; <i>μ</i><sub>rev</sub> ∈ [0.70, 1.00] (后锁) }}<br/>
    |<i>J<sub>x</sub></i>| ≤ <i>μ<sub>x</sub>J<sub>n</sub></i>, &nbsp; |<i>J<sub>y</sub></i>| ≤ <i>μ<sub>y</sub>J<sub>n</sub></i>, <span class="eq-gap"></span>
    <b>J</b><sub>med</sub> = +<b>J</b>, <span class="eq-gap"></span>
    <b>F</b><sub><i>b</i></sub> += −{_frac('<b>J</b>', 'Δ<i>t</i>')}, &nbsp; <b>τ</b><sub><i>b</i></sub> += <b>r</b><sub>lever</sub> × (−{_frac('<b>J</b>', 'Δ<i>t</i>')})
  </div>
  <div class="eq-num">(9)</div>
</div>

<p class="noindent">式中：偏置分离速度 <span class="sym"><i>v</i><sub>bias</sub> = min(0.3<i>δ</i> / Δ<i>t</i>, 1.5)</span> 用于稳定消除微小残余穿透；前置 2 个 CY-15A 万向牛眼轮设为各向同性低摩擦（<span class="sym"><i>μ<sub>x</sub></i> = <i>μ<sub>y</sub></i> = 0.015</span>），仅承担头部悬臂载荷而不阻滞推进与偏航。针对高轮缘在松散沙土中的高速穿入，MLS-MPM 求解器保留颗粒级轮胎外部排斥守卫以防止孤立颗粒滞留轮内。</p>

<p>各轮毂累计的接触力 <span class="sym"><b>F</b><sub><i>w</i></sub></span> 与力矩 <span class="sym"><b>T</b><sub><i>w</i></sub></span> 由移轴守恒函数按 50% / 50% 分配至所属体节前后端板，并严格补齐力臂平移力矩：</p>

<div class="eq-row">
  <div class="eq-body">
    <b>F</b><sub>plate</sub> += {_frac('1', '2')}<b>F</b><sub><i>w</i></sub>, <span class="eq-gap"></span>
    <b>τ</b><sub>plate</sub> += {_frac('1', '2')}<b>T</b><sub><i>w</i></sub> + (<b>p</b><sub><i>w</i></sub> − <b>p</b><sub>plate</sub>) × ({_frac('1', '2')}<b>F</b><sub><i>w</i></sub>)
  </div>
  <div class="eq-num">(10)</div>
</div>

<p class="noindent">192 段钢片胶囊体所受接触力则依据接触点沿钢片弧长的归一化坐标 <span class="sym"><i>u</i> ∈ [0, 1]</span>，按线性权重 <span class="sym">(1 − <i>u</i>, <i>u</i>)</span> 守恒归算至两端端板并补齐各自力臂叉乘力矩。</p>

<h3>4.2　ARPC 高速隐式轮地接触模型（训练与辨识层）</h3>

<p>高保真介质仿真单次 5 s 耗时约 4 min，难以直接用于大规模并行强化学习与短窗在线参数辨识。为此，平台在 <span class="mono">wheel_stiction.py</span> 中构建了各向异性棘轮接触斑模型（ARPC）。法向引入 Hunt-Crossley 非线性黏弹性接触律<sup>[7]</sup>并扩展弹塑性车辙卸载路径与行进松弛记忆，使法向弹性力与阻尼力在离地瞬间（<span class="sym"><i>δ</i> = 0</span>）同步归零：</p>

<div class="eq-row">
  <div class="eq-body">
    <i>F</i><sub>el</sub> = {{ <i>k</i><sub>hc</sub><i>δ<sup>p</sup></i> (加载), &nbsp; <i>γk</i><sub>hc</sub>(<i>δ</i> − <i>r</i><sub>rut</sub>)<i>δ</i><sup><i>p</i>−1</sup> (卸载, <i>γ</i> &gt; 1) }}, <span class="eq-gap"></span>
    <i>F<sub>n</sub></i> = <i>F</i><sub>el</sub> max(0, 1 − <i>α</i><sub>hc</sub><i>v<sub>z</sub></i>)<br/>
    <i>r</i><sub>rut,rel</sub> = <i>r</i><sub>rut</sub> exp(−<i>v</i><sub>horiz</sub>Δ<i>t</i> / <i>λ</i><sub>rut</sub>), <span class="eq-gap"></span>
    <i>r</i><sub>rut</sub><sup>+</sup> = max(<i>r</i><sub>rut,rel</sub>, (1 − 1/<i>γ</i>) max(<i>δ</i>, 0))
  </div>
  <div class="eq-num">(11)</div>
</div>

<p class="noindent">切向将轮转惯量 <span class="sym"><i>I<sub>w</sub></i></span>、滚动阻力 <span class="sym"><i>τ</i><sub>roll</sub></span>、单向棘轮反向间隙 <span class="sym"><i>θ</i><sub>backlash</sub></span>、刷毛弹性记忆 <span class="sym"><i>m<sub>x</sub></i></span>、Stribeck 静动摩擦跃变以及车辙侧壁推土阻力联立隐式求解：</p>

<div class="eq-row">
  <div class="eq-body">
    <i>f</i><sub><i>x</i>,trial</sub> = −<i>k<sub>s</sub>m<sub>x</sub></i> − (<i>k<sub>s</sub></i>Δ<i>t</i> + <i>c<sub>s</sub></i>)(<i>v<sub>x</sub></i> − <i>Rω</i>), <span class="eq-gap"></span>
    {_frac('<i>I<sub>w</sub></i>', 'Δ<i>t</i>')}(<i>ω</i> − <i>ω</i><sub>old</sub>) + <i>Rf<sub>x</sub></i> = ±<i>τ</i><sub>roll</sub>, <span class="eq-gap"></span>
    <i>ω</i> ≥ −{_frac('<i>θ</i><sub>backlash</sub>', 'Δ<i>t</i>')}<br/>
    <i>μ</i>(<i>v</i><sub>slip</sub>) = <i>μ<sub>k</sub></i>[1 + (<i>μ<sub>s</sub></i>/<i>μ<sub>k</sub></i> − 1) exp(−(<i>v</i><sub>slip</sub>/0.03)<sup>2</sup>)], <span class="eq-gap"></span>
    <i>f</i><sub>rut,lat</sub> = −<i>k</i><sub>rut</sub><i>r</i><sub>rut</sub> tanh(<i>v<sub>y</sub></i> / 0.02)
  </div>
  <div class="eq-num">(12)</div>
</div>

<p class="noindent">并附加原地转向阻力矩 <span class="sym"><i>τ<sub>z</sub></i> = −(2/3)<i>μ</i><sub>piv</sub><i>r</i><sub>patch</sub><i>F<sub>n</sub></i> tanh(<i>ω<sub>z</sub></i>/0.15)</span>。式 (11)～(12) 解析导出的切线刚度与切线阻尼系数直接组装至第 2.2 节的 72×72 端板 Schur 补矩阵，从而保证大步长零速静摩擦切换时数值稳定无高频抖振。图 5 对比了两类接触机制的物理特征，表 5 列出五类地形标定映射后的 ARPC 参数配置。</p>

<div class="fig-wrap">
  {_svg_contact_dual()}
  <div class="fig-cap"><b>图 5</b>　高保真不对称摩擦锥与 ARPC 弹塑性车辙滞回及 Stribeck 特性示意</div>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap">表 5　五类地形对应的 ARPC 隐式轮地接触参数配置（v2_rl_terrain_env.py）</div>
  <table>
    <thead>
      <tr>
        <th style="width:14%">地形类别</th>
        <th style="width:10%">滚阻系数</th>
        <th style="width:12%">法向刚度 <i>k</i><sub>hc</sub></th>
        <th style="width:11%">卸载比 <i>γ</i></th>
        <th style="width:11%">侧壁阻力 <i>k</i><sub>rut</sub></th>
        <th style="width:11%">侧向附着比</th>
        <th style="width:9%">摩擦 <i>μ</i></th>
        <th style="width:10%">微起伏</th>
        <th style="width:12%">主导力学特征</th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="c">干沙 (sand)</td><td class="c">0.14</td><td class="c">1.2×10<sup>4</sup></td><td class="c">4.20</td><td class="c">0</td><td class="c">0.04</td><td class="c">0.80</td><td class="c">1.5 mm</td><td class="c">深辙易侧滑</td></tr>
      <tr><td class="c">湿黏土 (soil)</td><td class="c">0.18</td><td class="c">1.8×10<sup>4</sup></td><td class="c">3.60</td><td class="c">750</td><td class="c">1.35</td><td class="c">0.80</td><td class="c">2.0 mm</td><td class="c">侧壁高锚定</td></tr>
      <tr><td class="c">泥巴地 (mud)</td><td class="c">0.20</td><td class="c">1.1×10<sup>4</sup></td><td class="c">4.50</td><td class="c">480</td><td class="c">1.15</td><td class="c">0.68</td><td class="c">2.2 mm</td><td class="c">软陷高滚阻</td></tr>
      <tr><td class="c">碎石 (gravel)</td><td class="c">0.16</td><td class="c">3.8×10<sup>4</sup></td><td class="c">1.80</td><td class="c">0</td><td class="c">0.04</td><td class="c">0.82</td><td class="c">7.0 mm</td><td class="c">硬起伏高滑移</td></tr>
      <tr><td class="c">草地 (grass)</td><td class="c">0.065</td><td class="c">2.4×10<sup>4</sup></td><td class="c">1.15</td><td class="c">240</td><td class="c">1.30</td><td class="c">0.88</td><td class="c">1.6 mm</td><td class="c">低滚阻强回弹</td></tr>
    </tbody>
  </table>
</div>

<!-- ==================== SECTION 5 ==================== -->
<h2>5　引擎性能对比、物理定律校验与五地形仿真</h2>

<h3>5.1　跨引擎稳定性、精度与计算吞吐定量对比</h3>

<p>相较于通用刚体引擎或单一软体框架，自研平台（<span class="mono">serpworm + flexgraph</span>）的核心优势体现在极端刚柔耦合稳定性、物理接触保真度以及端到端 GPU/Rust 计算吞吐三个层面。针对 0.22 mm 薄宽 65Mn 弹簧钢片（截面惯性矩各向异性比 <i>I<sub>z</sub></i>/<i>I<sub>y</sub></i> = 5 289，最高模态频率 58.46 MHz，显式积分 CFL 临界步长仅 5.45 ns）、40 N 闭环双端板压缩、软刚极端质量比（<i>m</i><sub>soft</sub>/<i>m</i><sub>rigid</sub> ∈ [0.5, 10]）以及近不可压缩软体（<i>ν</i> = 0.49）等典型难题，本文在统一基准脚本（<span class="mono">engine_comparison_results.json</span> 与 <span class="mono">route_a_arena_results.json</span>）中与 MuJoCo 4.0/4.1、PyElastica 1.0 及 PyBullet 开展实测对比，结果如表 6 与图 6 所示。</p>

<div class="tbl-wrap">
  <div class="tbl-cap">表 6　极端刚柔耦合与大变形工况下跨引擎稳定性及精度实测对比</div>
  <table>
    <thead>
      <tr>
        <th style="width:20%">基准测试工况</th>
        <th style="width:24%">本文 FlexGraph 实测</th>
        <th style="width:22%">MuJoCo 4.0 / 4.1</th>
        <th style="width:18%">PyElastica 1.0</th>
        <th style="width:16%">PyBullet</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="c">薄钢片最大稳定步长<br/>(58.46 MHz 刚性模态)</td>
        <td class="c"><b>2 000 μs</b> 稳定<br/>(隐式共旋，0 失败)</td>
        <td class="c">3D FEM 在 1 μs 第 3 步发散<br/>(v4 已移除 mj_cable)</td>
        <td class="c">仅 ≤10 μs 稳定<br/>(≥50 μs 第 2–3 步崩裂)</td>
        <td class="c">显式欧拉 1 μs<br/>第 4 步即发散</td>
      </tr>
      <tr>
        <td class="c">悬臂大变形挠度<br/>(0.35 N, 末角 41.35°)</td>
        <td class="c"><i>x</i><sub>tip</sub> 误差 <b>0.0074%</b><br/><i>dz</i> 误差 <b>0.0217%</b></td>
        <td class="c">无原生薄带<br/>大变形解析梁</td>
        <td class="c">细步长下可解<br/>(DER 偏差约 0.20%)</td>
        <td class="c">0.1 N 工况下<br/>振荡幅值 1.74 mm</td>
      </tr>
      <tr>
        <td class="c">40 N 闭环双端板<br/>(封闭运动链刚度)</td>
        <td class="c">间隙 <b>0.0034 mm</b><br/>(34 774 steps/s)</td>
        <td class="c">Weld 撕裂 <b>94.70 mm</b><br/>(|<i>q</i>̈|<sub>max</sub> = 3.48×10<sup>6</sup>)</td>
        <td class="c">—</td>
        <td class="c">Fixed 间隙 <b>8.74 mm</b><br/>(13 458 steps/s)</td>
      </tr>
      <tr>
        <td class="c">软刚极端质量比<br/>(<i>m</i><sub>s</sub>/<i>m</i><sub>r</sub> = 0.5×～10×)</td>
        <td class="c">动量误差 10<sup>−16</sup>～5.7×10<sup>−15</sup><br/>附着误差 0.13～0.17 mm</td>
        <td class="c">Flexcomp 在第 5–9 步<br/>BADQACC 崩裂 (撕裂 27–40 mm)</td>
        <td class="c">—</td>
        <td class="c">线动量相对误差<br/><b>28.0×～112.9×</b></td>
      </tr>
      <tr>
        <td class="c">近不可压缩抗锁死<br/>(<i>ν</i> = 0.49, 相对 P2-FEM)</td>
        <td class="c">ANP 挠度误差 <b>15.75%</b><br/>(Cook 膜误差 19.3%)</td>
        <td class="c">Discrete 误差 <b>63.33%</b><br/>(Euler 第 6 步崩溃)</td>
        <td class="c">—</td>
        <td class="c">NeoHookean 误差<br/><b>150.11%</b> (发生倒翻)</td>
      </tr>
    </tbody>
  </table>
  <div class="tbl-note">注：钢片对比与闭环 40 N 测试于 RTX 5090 / Linux（MuJoCo 4.0.1）完成；质量比与不可压缩对比于 RTX 5060 / Win11（MuJoCo 4.1.0）完成。此外，在 4 mm 锐刃压入 8 cm 粗网格软体工况下，本文 VF+EE 连续接触防穿模有效拦截（10.88 N），而仅顶点检测发生完全穿透。</div>
</div>

<div class="fig-wrap">
  <img src="{route_a_uri}" class="img-route" alt="跨引擎极端质量比、不可压缩锁死、锐刃穿模与软刚吞吐对比"/>
  <div class="subfig-label">(a) 极端质量比稳定性、近不可压缩抗锁死、锐刃防穿模与软刚 CUDAGraph 吞吐扩展</div>
  <img src="{rtf_uri}" class="img-rtf" alt="同机 RTX 5060 跨引擎实时倍率对比"/>
  <div class="subfig-label">(b) 同机跨引擎实时倍率 RTF 对比（Unitree Go2 与五箱体主动接触堆叠）</div>
  <div class="fig-cap"><b>图 6</b>　自研平台与主流物理引擎在极端耦合稳定性及计算吞吐上的实测对比</div>
</div>

<p>除稳定性优势外，平台通过零 nvcc 运行时 NVRTC 融合内核、并行 Schur 补凝聚、CUDAGraph 捕获以及纯 Rust 硬件在环后端，实现了跨数量级的速率提升（表 7）。同时，平台原生支持精确可微梯度回传（隐函数定理 IFT 与可微 PBR 光追梯度余弦相似度均达 1.00000000），在 Franka 抓取任务上驱动解析 SHAC 较 PPO 取得 5.56× 样本效率与 5.82× 墙钟时间加速；NVRTC 磁盘 CUBIN 缓存使热启动编译提速 107×～354×（<span class="mono">RomHyperCore</span> 由 122.4 s 降至 0.36 s）；纯 Rust <span class="mono">.swb</span> 部署推理中位延迟仅 4.1～17.8 μs。单节万能试验机全行程标定中，修正厚度 <i>t</i> = 0.22 mm 后力-位移 RMSE 仅 0.138 N、<i>R</i><sup>2</sup> = 0.99986（未标定旧默认 <i>t</i> = 0.15 mm 时 RMSE 达 24.56 N、<i>R</i><sup>2</sup> = −3.50）。</p>

<div class="tbl-wrap">
  <div class="tbl-cap">表 7　同机跨引擎吞吐对比及本课题刚柔本体求解器多级加速演进</div>
  <table>
    <thead>
      <tr>
        <th style="width:28%">测试场景 / 求解器阶段</th>
        <th style="width:12%">并行规模</th>
        <th style="width:20%">实测吞吐速率</th>
        <th style="width:15%">加速倍率 / RTF</th>
        <th style="width:11%">显存 / 内存</th>
        <th style="width:14%">硬件 / 精度备注</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Go2 四足 (FlexGraph GPU)</td>
        <td class="c"><i>B</i> = 4 096</td>
        <td class="c"><b>13.22 M sub/s</b></td>
        <td class="c"><b>66 080×</b> RTF</td>
        <td class="c">44.8 MB</td>
        <td class="c">较 MuJoCo 16T <b>35.0×</b></td>
      </tr>
      <tr>
        <td>Go2 四足 (MuJoCo 4.1 / PyBullet)</td>
        <td class="c"><i>B</i> = 64 / 1</td>
        <td class="c">377.1 k / 4.47 k sub/s</td>
        <td class="c">1 886× / 22.4×</td>
        <td class="c">4.8 / 0.5 MB</td>
        <td class="c">16T 批 / 1T（基准）</td>
      </tr>
      <tr>
        <td>5 箱体主动接触 (FlexGraph GPU)</td>
        <td class="c"><i>B</i> = 1 024</td>
        <td class="c"><b>1.16 M sub/s</b></td>
        <td class="c"><b>5 812×</b> RTF</td>
        <td class="c">18.6 MB</td>
        <td class="c">较 MuJoCo 16T <b>3.78×</b></td>
      </tr>
      <tr>
        <td>软刚 CUDAGraph (120 四面体)</td>
        <td class="c"><i>B</i> = 1 024</td>
        <td class="c"><b>41 271 env/s</b></td>
        <td class="c">较 MJ 8T <b>11.75×</b></td>
        <td class="c">45.7 MB</td>
        <td class="c">较 PyBullet 1T <b>356.4×</b></td>
      </tr>
      <tr>
        <td>SerpWorm 旧版 Python CPU</td>
        <td class="c"><i>B</i> = 1</td>
        <td class="c">0.080 / 0.269 pol/s</td>
        <td class="c">0.008× / 0.027×</td>
        <td class="c">—</td>
        <td class="c">AMD / Xeon (E16, 0.25 ms)</td>
      </tr>
      <tr>
        <td>SerpWorm-5 Rust 原生 Schur</td>
        <td class="c"><i>B</i> = 1 / 16</td>
        <td class="c">2 289 / 6 086 steps/s</td>
        <td class="c"><b>22.3× / 59.4×</b></td>
        <td class="c">—</td>
        <td class="c">较 Python GPUCore (1T)</td>
      </tr>
      <tr>
        <td>SerpWorm RTX 5090 <span class="mono">segment_lu</span></td>
        <td class="c">批量</td>
        <td class="c">31.0 pol/s</td>
        <td class="c">1.0× (3.1× RTF)</td>
        <td class="c">9.85 GB</td>
        <td class="c">E16, dt=0.5 ms 基线</td>
      </tr>
      <tr>
        <td>SerpWorm RTX 5090 <span class="mono">fused_cuda</span></td>
        <td class="c">批量</td>
        <td class="c"><b>2 403 pol/s</b></td>
        <td class="c"><b>77.6×</b> (240× RTF)</td>
        <td class="c">3.39 GB</td>
        <td class="c">E16, 显存下降 65.6%</td>
      </tr>
      <tr>
        <td>SerpWorm + ARPC 软土 (E8, 1 ms)</td>
        <td class="c">批量</td>
        <td class="c"><b>9 347 pol/s</b></td>
        <td class="c"><b>301.7×</b> (935× RTF)</td>
        <td class="c">1.72 GB</td>
        <td class="c">RTX 5090 隐式耦合</td>
      </tr>
      <tr>
        <td><span class="mono">RomHyperCore V2</span> (SoA)</td>
        <td class="c"><i>B</i> = 4 096</td>
        <td class="c"><b>221 865 pol/s</b></td>
        <td class="c">较 610 节点 FEM <b>1 322×</b></td>
        <td class="c">147.9 MB</td>
        <td class="c">RTX 5060, RMS 4.09 mm</td>
      </tr>
    </tbody>
  </table>
  <div class="tbl-note">注：Go2、5 箱体、软刚 CUDAGraph 与 <span class="mono">RomHyperCore V2</span> 均于同一台 RTX 5060 Laptop GPU + 16 线程 CPU 实测（<span class="mono">audit_tables.tex</span>）；SerpWorm 8 弯管主动接触吞吐为 7.99 M sub/s。</div>
</div>

<h3>5.2　经典岩土与弹性力学定律及纯介质动态验证</h3>

<p>在接入整机闭环仿真前，四类底层地形求解器分别接受解析定律与岩土标准试验独立校验（脚本 <span class="mono">prove_4terrain_terramechanics.py</span>），汇总结果如图 7 所示。各子项核心指标如下：沙地 MPM 承压沉陷曲线符合 Bekker-Wong 幂律（拟合指数 <i>n</i> = 0.765，决定系数 <i>R</i><sup>2</sup> = 0.9875），设定内摩擦角 <i>φ</i> = 28°、34°、40° 时的坍塌休止角实测为 28.9°、31.9°、34.6°（平均绝对误差 2.78°）；黏土 MPM 恒容直剪试验（ASTM D6528 规程）中，无黏聚沙土拟合截距 <i>ĉ</i> = −0.16 kPa（理论 0.00 kPa，<i>R</i><sup>2</sup> = 0.9980），湿润壤土拟合截距 <i>ĉ</i> = 2.03 kPa（理论 2.20 kPa，<i>R</i><sup>2</sup> = 0.9960），且高黏聚土柱（<i>c</i> = 3.0 kPa）坍塌后高度保持率达 0.96（无黏聚沙仅 0.44）；碎石 DEM 球体碰撞法向力相对 Hertz 解析解均值与最大误差均为 0.0000%，恢复系数平均绝对误差 0.027，斜坡滚动临界角 14.04°（倾角 &lt;14° 自锁，&gt;15° 滚落）；草地 Cosserat 柔杆小挠度（<i>λ</i> = 0.05）相对误差 0.028%，大挠度（<i>λ</i> ≤ 5.5）相对 Bisshopp–Drucker Elastica 解析解<sup>[8]</sup>偏差不超过 0.70% <i>L</i>，牛顿第三定律相对误差 4.9×10<sup>−9</sup>，卸载后叶梢高度由 <i>z</i>/<i>L</i> = 0.28 恢复至 1.00（回弹率 99.6%）。</p>

<div class="fig-wrap">
  <img src="{proof_uri}" class="img-proof" alt="四类地形求解器经典物理定律定量验证汇总图"/>
  <div class="fig-cap"><b>图 7</b>　各介质求解器经典岩土与弹性力学定律验证及整机全承重反力平衡汇总</div>
</div>

<p>为进一步通过直观动态过程核查地形介质自身力学行为（排除机器人结构干扰），本文按照土力学与颗粒介质领域通用的基准实验规程，在 RTX 5060 GPU 上独立运行并光追渲染了五组无机器人纯地形动态验证试验视频（图 8 展示其中四组对比试验的关键帧）：（1）194 325 粒子沙柱坍塌绕铝墩分流试验，自然涌现弓形波与墩后干区尾迹；（2）力控 Bevameter 圆柱压轮加载-卸载试验（0→18.0 kPa，每床 288 800 细颗粒随机采样，连续拉格朗日粒子级接触，无摩擦抬轮），加载段单调无回弹（回弹量为 0.0 mm），干沙（<i>c</i> = 0，<i>φ</i> = 28°）峰值凹陷 44.8 mm、抬轮瞬间深 38.4 mm 后侧壁发生显著滑塌回填 15.9 mm（坑缘最大内流 24.9 mm）并保留 22.5 mm 塑性漏斗坑（<i>R</i><sup>2</sup> = 0.999），湿黏土（<i>c</i> = 1 200 Pa，<i>φ</i> = 24°）峰值凹陷 11.3 mm、卸载后稳定保持 8.0 mm 塑性凹痕（滑塌回填仅 0.01 mm，<i>R</i><sup>2</sup> = 0.9999）；（3）纯三维超细粒子云圆柱坍塌黏聚性对照试验（每柱 244 610 随机颗粒，粒径 2.5 mm，0.12× 慢放），干沙坍塌至休止角 25.6°（<i>H</i>/<i>H</i><sub>0</sub> = 0.47，扩径比 1.94），软湿黏土（<i>c</i> = 350 Pa）产生明显的弹塑性鼓肚变形（<i>H</i>/<i>H</i><sub>0</sub> = 0.82，扩径比 1.15）；（4）786 颗三维碎石 DEM 压板成坑（332 颗位移 &gt;5 mm，峰值反力 128.3 N）与双倾角滑槽试验（临界角 <i>θ<sub>c</sub></i> = 14.04°，11° 槽锁死位移 4.1 mm，22° 槽加速滚落至挡板位移 262.7 mm）；（5）2 400 株 Cosserat 草叶单轮碾压回弹试验，叶高由 <i>z</i>/<i>L</i> = 1.00 压弯至 0.383 后恢复至 0.994（回弹率 99.7%，峰值水平阻力 3.75 N）。</p>

<div class="fig-wrap">
  <img src="{tv4_uri}" class="img-tv4" alt="四组无机器人纯地形物理验证动态试验关键帧"/>
  <div class="fig-cap"><b>图 8</b>　无机器人纯介质动态验证试验关键帧（对应实时光追验证视频集 <span class="mono">runs/demos/terrain_validation</span>）</div>
</div>

<h3>5.3　五类可变形地形无硬地板全承重闭环仿真</h3>

<p>将最小能耗协同策略（偏航指令幅值 ±29°）无参数修改迁入关闭刚性支撑平面的五类高精度介质中运行 5.066 s，经自研光追模块 <span class="code-id">GpuPbrCamera</span> 直接读取仿真轨迹渲染的局部近景如图 9 所示，各项定量力学与能耗统计见表 8。需要指出的是，场景远景采用了计算力学常用的“活跃计算走廊 + 无缝外围静态延展”渲染策略：机器人接触区域（约 2.85 m × 0.84 m）全部由真实颗粒、砾石或柔杆实时求解，无接触远景仅拼接同材质静态地貌以避免显存浪费。</p>

<div class="fig-wrap">
  <div class="t-row-3">
    <div class="t-cell">
      <img src="{u_sand}" alt="干燥松散沙地仿真近景"/>
      <div class="subfig-label">(a) 干燥松散沙地（MLS-MPM）</div>
    </div>
    <div class="t-cell">
      <img src="{u_soil}" alt="湿润黏性土壤仿真近景"/>
      <div class="subfig-label">(b) 湿润黏性土壤（MLS-MPM）</div>
    </div>
    <div class="t-cell">
      <img src="{u_mud}" alt="饱和粘塑性泥地仿真近景"/>
      <div class="subfig-label">(c) 饱和粘塑性泥地（MLS-MPM）</div>
    </div>
  </div>
  <div class="t-row-2">
    <div class="t-cell">
      <img src="{u_gravel}" alt="三维离散碎石滩仿真近景"/>
      <div class="subfig-label">(d) 三维离散碎石滩（GPU DEM）</div>
    </div>
    <div class="t-cell">
      <img src="{u_grass}" alt="弹性植被草地仿真近景"/>
      <div class="subfig-label">(e) 弹性植被草地（Cosserat）</div>
    </div>
  </div>
  <div class="fig-cap"><b>图 9</b>　PA12 六节样机在五类无硬地板可变形地形上的闭环全承重仿真渲染结果（<i>t</i> = 5.066 s）</div>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap">表 8　五类可变形地形无硬地板闭环全承重仿真定量结果（总重力 36.76 N，时长 5.066 s）</div>
  <table>
    <thead>
      <tr>
        <th style="width:12%">地形类别</th>
        <th style="width:11%">前移距离<br/>(cm)</th>
        <th style="width:13%">平均支承反力<br/><i>F<sub>z</sub></i> (N)</th>
        <th style="width:10%">反力误差<br/>|Δ<i>F<sub>z</sub></i>|</th>
        <th style="width:14%">特征介质响应</th>
        <th style="width:10%">平均功率<br/>(W)</th>
        <th style="width:8%">CoT</th>
        <th style="width:12%">冲量保留率<br/>(限幅次数)</th>
        <th style="width:10%">仿真耗时<br/>(s)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="c">干沙</td>
        <td class="c">+{sand['forward_distance_m']*100:.1f}</td>
        <td class="c">{sand['mean_total_fz_n']:.2f}</td>
        <td class="c">{sand['fz_rel_err']*100:.2f}%</td>
        <td class="c">辙深 {sand['rut_depth_mm']:.2f} mm</td>
        <td class="c">{sand['mean_power_w']:.2f}</td>
        <td class="c">{sand['cot']:.2f}</td>
        <td class="c">100.0% (0)</td>
        <td class="c">{sand['wall_time_s']:.1f}</td>
      </tr>
      <tr>
        <td class="c">湿黏土</td>
        <td class="c">+{soil['forward_distance_m']*100:.1f}</td>
        <td class="c">{soil['mean_total_fz_n']:.2f}</td>
        <td class="c">{soil['fz_rel_err']*100:.2f}%</td>
        <td class="c">陷深 {soil['rut_depth_mm']:.2f} mm</td>
        <td class="c">{soil['mean_power_w']:.2f}</td>
        <td class="c">{soil['cot']:.2f}</td>
        <td class="c">100.0% (0)</td>
        <td class="c">{soil['wall_time_s']:.1f}</td>
      </tr>
      <tr>
        <td class="c">饱和泥地</td>
        <td class="c">+{mud['forward_distance_m']*100:.1f}</td>
        <td class="c">{mud['mean_total_fz_n']:.2f}</td>
        <td class="c">{mud['fz_rel_err']*100:.2f}%</td>
        <td class="c">辙深 {mud['rut_depth_mm']:.2f} mm</td>
        <td class="c">{mud['mean_power_w']:.2f}</td>
        <td class="c">{mud['cot']:.2f}</td>
        <td class="c">100.0% (0)</td>
        <td class="c">{mud['wall_time_s']:.1f}</td>
      </tr>
      <tr>
        <td class="c">三维碎石</td>
        <td class="c">+{gravel['forward_distance_m']*100:.1f}</td>
        <td class="c">{gravel['mean_total_fz_n']:.2f}</td>
        <td class="c">{gravel['fz_rel_err']*100:.2f}%</td>
        <td class="c">{f"{gravel['n_stones_moved_gt_5mm']:,}".replace(',', ' ')} 颗移&gt;5 mm</td>
        <td class="c">{gravel['mean_power_w']:.2f}</td>
        <td class="c">{gravel['cot']:.2f}</td>
        <td class="c">{gravel_ret_pct:.1f}% ({gravel_clamps})</td>
        <td class="c">{gravel['wall_time_s']:.1f}</td>
      </tr>
      <tr>
        <td class="c">弹性草地</td>
        <td class="c">+{grass['forward_distance_m']*100:.1f}</td>
        <td class="c">{grass['mean_total_fz_n']:.2f}</td>
        <td class="c">{grass['fz_rel_err']*100:.2f}%</td>
        <td class="c">回弹 {grass['wake_elastic_recovery_pct']:.1f}%</td>
        <td class="c">{grass['mean_power_w']:.2f}</td>
        <td class="c">{grass['cot']:.2f}</td>
        <td class="c">100.0% (0)</td>
        <td class="c">{grass['wall_time_s']:.1f}</td>
      </tr>
    </tbody>
  </table>
  <div class="tbl-note">注：数据取自 <span class="mono">serpworm_4terrain_summaries.json</span>；碎石工况砾石平均转角 {gravel['mean_stone_rot_deg']:.1f}°，草地轮迹弯曲均值 {grass['wheel_track_bend_deg']:.1f}°。</div>
</div>

<p>由表 8 可见，五类地形在关闭刚性平面支撑条件下均围绕整机重力 36.76 N 实现稳态支承平衡，相对误差不超过 1.02%（碎石工况低至 0.19%），且沙、土、泥、草四类地形全程零平动冲量限幅。力学差异符合土力学直觉：草地滚阻最低且回弹明显（前移 +50.0 cm，CoT = 1.97）；湿黏土因车辙侧壁提供稳定锚定反力而推进顺畅（+40.6 cm，CoT = 2.12）；干沙与泥地因无黏滑移或高阻尼拖曳导致能耗上升（CoT = 4.17 与 3.37）；三维碎石滩中 7 104 颗砾石发生超过 5 mm 位移，阻力最高但未出现失速或翻覆（头部最低离地间隙 ≥ 19.2 mm）。</p>

<h3>5.4　在自主适应与在线动力学更新实验中的应用</h3>

<p>依托第 4.2 节的高速隐式 ARPC 接触模型，该仿真架构分别支撑了两类跨场景自主协同控制实验。第一类为借鉴快速运动适应思想<sup>[9]</sup>的无视觉本体感知在线适应实验：单一策略权重仅依赖 24 步本体历史反馈，在 32 s 内连续穿越干沙、黏土、碎石与草地达 5.06 m，平均 CoT 保持为 1.49，并随阻力与滑移变化自主切换步态幅频（图 10(a)）。第二类为面向分布外突发失配（如附加负载、油泥粘附与拉绳松弛）的两层在线动力学模型更新实验：借鉴离线特征与在线自适应分层思想<sup>[10]</sup>，在 0.06 s 内检测模型异常后触发 0.6 s 短窗物理参数批辨识（耗时约 2.8 s），并叠加单步 79～81 μs 的 4 维递推最小二乘（RLS）残差补偿（图 10(b)），1.0 s 前瞻轨迹预测误差较无更新基线分别下降 96.3% 与 98.9%。进一步在严格禁用隐藏状态克隆、仅凭头架位姿（<span class="mono">plate 11</span>）与 17 路舵机编码器观测的条件下，场景 A（突变负载与油泥）1.0 s 预测误差仍可压降 89.1%（323.94 mm 降至 35.29 mm，质量辨识误差 8.21%），场景 B（拉绳松弛）压降 63.5%（松弛量辨识误差 5.7%）。</p>

<div class="fig-wrap">
  <div class="two-fig">
    <div>
      <img src="{s5_c2_uri}" alt="无视觉跨四地形在线适应演进曲线"/>
      <div class="subfig-label">(a) 无视觉跨四地形连续在线适应</div>
    </div>
    <div>
      <img src="{s6_c2_uri}" alt="突发重载油泥两层在线动力学更新收敛曲线"/>
      <div class="subfig-label">(b) 突发失配两层在线动力学更新</div>
    </div>
  </div>
  <div class="fig-cap"><b>图 10</b>　基于 ARPC 接触模型的自主协同控制闭环实验曲线</div>
</div>

<div style="break-inside: avoid; page-break-inside: avoid;">
<h3>5.5　工程近似与方法局限性讨论</h3>

<p>为保证技术说明的严谨性与可复现性，表 9 客观列出当前仿真平台所采用的主要工程近似及其影响范围。</p>

<div class="tbl-wrap">
  <div class="tbl-cap">表 9　本文仿真平台主要工程近似与适用边界说明</div>
  <table>
    <thead>
      <tr>
        <th style="width:22%">近似 / 边界项</th>
        <th style="width:42%">当前代码实现现状</th>
        <th style="width:36%">适用边界与后续改进方向</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="c">活跃计算域与远景延展</td>
        <td>真实颗粒、砾石或柔杆仅布置在约 2.85 m × 0.84 m 的通行走廊内；无接触远景为同材质静态延展渲染。</td>
        <td>接触带内力学求解完整；若扩展至大尺度转弯长程巡航，需引入随体滑动计算域（Sliding Box）。</td>
      </tr>
      <tr>
        <td class="c">分区交错耦合与保护限幅</td>
        <td>本体与介质每 2 ms 交错传力，端板接收端设安全限幅防尖峰。沙/土/泥/草平动冲量 100% 未削峰，碎石保留率 98.2%。</td>
        <td>非单一全局隐式大矩阵耦合；后续可将碎石硬碰撞局部接触步长进一步加密以消除 36 次限幅。</td>
      </tr>
      <tr>
        <td class="c">草地根系底土维数简化</td>
        <td>上层 10 200 株草叶为三维 Cosserat 柔杆；下层根系土层为 340×114 二维 Bekker-Wong 网格，未叠加三维颗粒。</td>
        <td>可准确再现承重、压痕与回弹，但无法模拟根系被撕裂后土块翻卷或深层掘进现象。</td>
      </tr>
      <tr>
        <td class="c">双层接触多保真分工</td>
        <td>全介质仿真（224～281 s/次）用于验证演示，大规模 RL 训练与约 2.8 s 在线辨识运行高速隐式 ARPC 模型。</td>
        <td>两层物理参数范围需持续通过实机户外滑移与能耗日志联合校准，以进一步缩小虚实迁移间隙。</td>
      </tr>
    </tbody>
  </table>
</div>
</div>

<!-- ==================== SECTION 6 ==================== -->
<h2>6　结　论</h2>

<p>本文针对 PA12 六节刚柔耦合机器人在复杂非结构化地形中的建模与接触交互问题，系统阐述了自研 GPU 多物理仿真平台（<span class="mono">serpworm + flexgraph</span>）的核心方程、实验标定、跨引擎对比及纯介质验证结果，得出以下结论：</p>

<p>（1）在本体建模与引擎效能方面，共旋三维梁单元结合并行块三对角 Thomas 消元与 72×72 端板 Schur 补凝聚，使薄宽钢片（各向异性比 5 289）稳定步长达到 2 000 μs（PyElastica 为 10 μs，MuJoCo 4.0 三维 FEM 在 1 μs 发散），40 N 闭环间隙仅 0.0034 mm（MuJoCo Weld 撕裂 94.70 mm）；同机吞吐较 MuJoCo 4.1（16 线程）提升 3.78×～35.0×，SerpWorm 融合内核与 <span class="mono">RomHyperCore V2</span> 较基线分别提速 301.7× 与 1 322×。修正钢片厚度后，压缩峰值（42.7 N vs 42.7 N，<i>R</i><sup>2</sup> = 0.99986）与双拉绳三模式位移误差（≤ 0.4 mm）均与实测高度一致。</p>

<p>（2）在地形与接触交互方面，MLS-MPM、GPU DEM 与 Cosserat+Bekker-Wong 三套求解器通过了压陷幂律、恒容直剪、Hertz 碰撞、斜坡滚动临界角及 Elastica 大挠度定律验证，五组无机器人纯介质动态视频试验亦再现了力控滞回（<i>R</i><sup>2</sup> = 0.973 / 0.999，加载回弹 0.0 mm）、黏聚保形（0.49 vs 0.96）、碎石临界角（11° 自锁 / 22° 滚落）与草叶回弹（99.7%）；五类无硬地板整机闭环仿真平均支承反力相对误差为 0.19%～1.02%。</p>

<p>（3）在工程闭环与边界方面，经物理标定映射的 ARPC 隐式接触模型支撑起无视觉跨地形在线适应与突发失配双层在线动力学模型更新（仅用头架位姿与 17 路舵机编码器时场景 A 前瞻误差下降 89.1%）。后续工作将重点开展户外真机滑移能耗对照标定、随体滑动颗粒计算域扩展及碎石硬碰撞子步加密。</p>

<!-- ==================== REFERENCES ==================== -->
<h2>参考文献</h2>
<div class="refs">
  <div class="ref-item"><div class="ref-idx">[1]</div><div class="ref-text">Li M, Ferguson Z, Schneider T, et al. Incremental potential contact: intersection- and inversion-free, large-deformation dynamics[J]. ACM Transactions on Graphics, 2020, 39(4): 49.</div></div>
  <div class="ref-item"><div class="ref-idx">[2]</div><div class="ref-text">Du T, Wu K, Ma P, et al. DiffPD: differentiable projective dynamics[J]. ACM Transactions on Graphics, 2022, 41(2): 16.</div></div>
  <div class="ref-item"><div class="ref-idx">[3]</div><div class="ref-text">Klár G, Gast T, Pradhana A, et al. Drucker-Prager elastoplasticity for sand animation[J]. ACM Transactions on Graphics, 2016, 35(4): 1-12.</div></div>
  <div class="ref-item"><div class="ref-idx">[4]</div><div class="ref-text">Hu Y, Fang Y, Ge Z, et al. A moving least squares material point method with displacement discontinuity and two-way rigid body coupling[J]. ACM Transactions on Graphics, 2018, 37(4): 1-14.</div></div>
  <div class="ref-item"><div class="ref-idx">[5]</div><div class="ref-text">Ai J, Chen J F, Rotter J M, et al. Assessment of rolling resistance models in discrete element simulations[J]. Powder Technology, 2011, 206(3): 269-282.</div></div>
  <div class="ref-item"><div class="ref-idx">[6]</div><div class="ref-text">Bekker M G. Introduction to Terrain-Vehicle Systems[M]. Ann Arbor: University of Michigan Press, 1969.</div></div>
  <div class="ref-item"><div class="ref-idx">[7]</div><div class="ref-text">Hunt K H, Crossley F R E. Coefficient of restitution interpreted as damping in vibroimpact[J]. Journal of Applied Mechanics, 1975, 42(2): 440-445.</div></div>
  <div class="ref-item"><div class="ref-idx">[8]</div><div class="ref-text">Bisshopp K E, Drucker D C. Large deflection of cantilever beams[J]. Quarterly of Applied Mathematics, 1945, 3: 272-275.</div></div>
  <div class="ref-item"><div class="ref-idx">[9]</div><div class="ref-text">Kumar A, Fu Z, Pathak D, et al. RMA: rapid motor adaptation for legged robots[C]//Proceedings of Robotics: Science and Systems. 2021.</div></div>
  <div class="ref-item"><div class="ref-idx">[10]</div><div class="ref-text">O'Connell M, Shi G, Shi X, et al. Neural-Fly enables rapid learning for agile flight in strong winds[J]. Science Robotics, 2022, 7(66): eabm6597.</div></div>
</div>

</body>
</html>
"""


def main() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summ_path = REPO_ROOT / 'runs' / 'demos' / 'four_terrains_v2' / 'serpworm_4terrain_summaries.json'
    v2_summ = json.loads(summ_path.read_text(encoding='utf-8'))

    html = _build_html(v2_summ)
    HTML_PATH.write_text(html, encoding='utf-8')
    print(f'[HTML Written] {HTML_PATH} ({len(html):,} chars)', flush=True)

    header_tmpl = (
        '<div style="width:100%;font-family:SimSun,Times New Roman,serif;font-size:8px;'
        'color:#333333;margin:0 17mm;text-align:center;'
        'border-bottom:0.5pt solid #444444;padding-bottom:2px;">'
        'PA12 刚柔耦合机器人多物理仿真与接触建模方法'
        '</div>'
    )
    footer_tmpl = (
        '<div style="width:100%;font-family:Times New Roman,SimSun,serif;font-size:8.5px;'
        'color:#333333;margin:0 17mm;text-align:center;">'
        '— <span class="pageNumber"></span> —'
        '</div>'
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=str(EDGE_EXE),
            headless=True,
            args=['--disable-gpu', '--no-sandbox', '--allow-file-access-from-files'],
        )
        page = browser.new_page()
        page.goto(HTML_PATH.resolve().as_uri(), wait_until='load')
        page.wait_for_timeout(800)
        page.pdf(
            path=str(PDF_PATH),
            format='A4',
            print_background=True,
            display_header_footer=True,
            header_template=header_tmpl,
            footer_template=footer_tmpl,
            margin={'top': '18mm', 'bottom': '18mm', 'left': '17mm', 'right': '17mm'},
        )
        browser.close()

    for old_png in PREVIEW_DIR.glob('page_*.png'):
        old_png.unlink()

    doc = fitz.open(str(PDF_PATH))
    n_pages = len(doc)
    for i, pg in enumerate(doc, start=1):
        pix = pg.get_pixmap(dpi=150)
        pix.save(str(PREVIEW_DIR / f'page_{i:02d}.png'))
    doc.close()

    size_mb = PDF_PATH.stat().st_size / (1024 * 1024)
    print(f'[PDF Saved] {PDF_PATH} ({n_pages} pages, {size_mb:.2f} MB)', flush=True)
    print(f'[Page PNGs] Rendered {n_pages} pages -> {PREVIEW_DIR}', flush=True)


if __name__ == '__main__':
    main()
