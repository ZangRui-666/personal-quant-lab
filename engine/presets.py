from engine.backtest import StrategyConfig

PRESETS: dict[str, StrategyConfig] = {
    "推荐方案B · 55%红利 + 15~30%沪深300双引擎": StrategyConfig(
        name="推荐方案B · 55%红利 + 15~30%沪深300双引擎",
        div_target=0.55,
        csi300_mode="dynamic",
        csi300_base=0.20,
        csi300_min=0.15,
        csi300_mid_cheap=0.25,
        csi300_max=0.30,
        cash_floor=0.15,
    ),
    "稳健方案A · 50%红利 + 15~30%沪深300双引擎": StrategyConfig(
        name="稳健方案A · 50%红利 + 15~30%沪深300双引擎",
        div_target=0.50,
        csi300_mode="dynamic",
        csi300_base=0.20,
        csi300_min=0.15,
        csi300_mid_cheap=0.25,
        csi300_max=0.30,
        cash_floor=0.15,
    ),
    "静态基准 · 50%红利 + 20%沪深300 + 30%现金": StrategyConfig(
        name="静态基准 · 50%红利 + 20%沪深300 + 30%现金",
        div_target=0.50,
        csi300_mode="fixed",
        csi300_base=0.20,
        cash_floor=0.15,
    ),
    "原HTML方案 · 85%红利 + 15%现金": StrategyConfig(
        name="原HTML方案 · 85%红利 + 15%现金",
        div_target=0.85,
        csi300_mode="fixed",
        csi300_base=0.00,
        cash_floor=0.15,
    ),
    "纯红利低波100 (100%买入持有)": StrategyConfig(
        name="纯红利低波100 (100%买入持有)",
        div_target=1.00,
        csi300_mode="buy_hold",
        csi300_base=0.00,
        cash_floor=0.00,
    ),
    "纯沪深300 (100%买入持有)": StrategyConfig(
        name="纯沪深300 (100%买入持有)",
        div_target=0.00,
        csi300_mode="buy_hold",
        csi300_base=1.00,
        cash_floor=0.00,
    ),
}
