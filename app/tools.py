"""
Agent tools for industrial maintenance scenarios.
Each tool has a name, description, parameter schema, and a call function.
"""

# ---- Fault code database (simulated) ----

_FAULT_CODES = {
    "C01": {
        "name": "轴承温度异常",
        "description": "轴承运行温度超出正常范围",
        "normal_range": "40°C - 85°C",
        "common_causes": ["润滑不足", "轴承磨损", "对中不良", "过载运行"],
        "handling": [
            "立即停机检查润滑系统",
            "测量轴承游隙",
            "检查对中状态，必要时重新对中",
            "确认负载是否在设计范围内",
        ],
        "related_sop": "设备巡检手册 第4章 轴承维护",
    },
    "C02": {
        "name": "冷却液流量不足",
        "description": "冷却系统流量低于设定阈值",
        "normal_range": "20-50 L/min",
        "common_causes": ["管路堵塞", "泵故障", "冷却液液位过低", "过滤器脏堵"],
        "handling": [
            "检查冷却液液位并补充",
            "清理管路滤网",
            "检查循环泵运行状态",
            "更换冷却液过滤器",
        ],
        "related_sop": "设备巡检手册 第6章 冷却系统维护",
    },
    "C03": {
        "name": "振动超限",
        "description": "设备振动幅值超过允许标准",
        "normal_range": "< 4.5 mm/s (ISO 10816-3)",
        "common_causes": ["转子不平衡", "联轴器磨损", "基础松动", "共振"],
        "handling": [
            "进行振动频谱分析定位振源",
            "检查转子动平衡",
            "紧固地脚螺栓",
            "检查联轴器磨损情况",
        ],
        "related_sop": "设备巡检手册 第2章 振动监测",
    },
    "C04": {
        "name": "电机过载",
        "description": "电机运行电流超过额定值",
        "normal_range": "不超过额定电流的110%",
        "common_causes": ["机械卡阻", "电压不平衡", "绕组绝缘老化", "传动部件磨损"],
        "handling": [
            "测量三相电流和电压",
            "检查机械传动部件",
            "测量绕组绝缘电阻",
            "确认供电电压三相平衡",
        ],
        "related_sop": "设备巡检手册 第3章 电气系统维护",
    },
    "C05": {
        "name": "润滑油品质劣化",
        "description": "润滑油理化指标超出使用标准",
        "normal_range": "粘度变化 < ±15%, 酸值 < 2.0 mgKOH/g",
        "common_causes": ["换油周期超期", "高温氧化", "水分混入", "金属磨粒污染"],
        "handling": [
            "取样进行油液分析",
            "立即更换润滑油",
            "检查密封件状态",
            "缩短后续换油周期至原定的一半",
        ],
        "related_sop": "设备巡检手册 第5章 润滑管理",
    },
}

_LUBRICATION_SCHEDULE = {
    "挤压机": {"周期": "500小时", "油脂型号": "EP-2 锂基润滑脂", "关键润滑点": ["主轴承", "连杆销", "滑板导轨"]},
    "冲压机": {"周期": "300小时", "油脂型号": "EP-1 锂基润滑脂", "关键润滑点": ["曲轴轴承", "滑块导轨", "飞轮轴承"]},
    "输送带": {"周期": "1000小时", "油脂型号": "通用锂基脂", "关键润滑点": ["滚筒轴承", "减速机"]},
    "空压机": {"周期": "2000小时", "油脂型号": "螺杆式压缩机油", "关键润滑点": ["主机螺杆", "轴承"]},
    "水泵": {"周期": "1500小时", "油脂型号": "EP-2 锂基润滑脂", "关键润滑点": ["泵轴轴承", "电机轴承"]},
    "切割机": {"周期": "400小时", "油脂型号": "EP-1 锂基润滑脂", "关键润滑点": ["主轴轴承", "导轨丝杠"]},
}


# ---- Tool definitions (OpenAI function-calling format) ----

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "fault_code_lookup",
            "description": "查询工业设备故障码的详细信息，包括故障名称、常见原因和处理步骤。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "故障码，如 C01, C02, C03, C04, C05",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "temperature_convert",
            "description": "温度单位换算：摄氏度(°C)、华氏度(°F)、开尔文(K)之间相互转换。",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "温度数值",
                    },
                    "from_unit": {
                        "type": "string",
                        "enum": ["C", "F", "K"],
                        "description": "原单位",
                    },
                    "to_unit": {
                        "type": "string",
                        "enum": ["C", "F", "K"],
                        "description": "目标单位",
                    },
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "power_calculate",
            "description": "三相交流电路功率计算，已知任意两个参数求第三个：功率(kW)、电压(V)、电流(A)，默认功率因数0.85。",
            "parameters": {
                "type": "object",
                "properties": {
                    "voltage": {
                        "type": "number",
                        "description": "线电压(V)，如 380",
                    },
                    "current": {
                        "type": "number",
                        "description": "线电流(A)，如 50",
                    },
                    "power_factor": {
                        "type": "number",
                        "description": "功率因数，默认 0.85",
                    },
                },
                "required": ["voltage", "current"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lubrication_cycle",
            "description": "查询指定工业设备的润滑保养周期、推荐油脂型号和关键润滑点。",
            "parameters": {
                "type": "object",
                "properties": {
                    "equipment": {
                        "type": "string",
                        "description": "设备类型名称，如 挤压机、冲压机、输送带、空压机、水泵、切割机",
                    }
                },
                "required": ["equipment"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unit_convert",
            "description": "通用工程单位换算：长度(mm/cm/m/inch)、压力(MPa/bar/psi)、流量(L/min, m³/h)等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "数值",
                    },
                    "from_unit": {
                        "type": "string",
                        "description": "原单位，如 MPa, bar, psi, mm, cm, m, inch, L_min, m3_h",
                    },
                    "to_unit": {
                        "type": "string",
                        "description": "目标单位",
                    },
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
]


# ---- Tool execution ----

def execute_tool(name: str, arguments: dict) -> str:
    """Execute a tool call and return the result as a formatted string."""
    if name == "fault_code_lookup":
        return _fault_code_lookup(arguments["code"].upper())
    elif name == "temperature_convert":
        return _temperature_convert(
            arguments["value"],
            arguments["from_unit"].upper(),
            arguments["to_unit"].upper(),
        )
    elif name == "power_calculate":
        return _power_calculate(
            arguments.get("voltage"),
            arguments.get("current"),
            arguments.get("power_factor", 0.85),
        )
    elif name == "lubrication_cycle":
        return _lubrication_cycle(arguments["equipment"])
    elif name == "unit_convert":
        return _unit_convert(
            arguments["value"],
            arguments["from_unit"],
            arguments["to_unit"],
        )
    else:
        return f"未知工具: {name}"


def _fault_code_lookup(code: str) -> str:
    info = _FAULT_CODES.get(code)
    if not info:
        codes = ", ".join(_FAULT_CODES.keys())
        return f"故障码 {code} 未收录。当前支持的故障码: {codes}"

    lines = [
        f"故障码 {code}: {info['name']}",
        f"描述: {info['description']}",
        f"正常范围: {info['normal_range']}",
        f"常见原因: {'; '.join(info['common_causes'])}",
        f"处理步骤:",
    ]
    for i, step in enumerate(info["handling"], 1):
        lines.append(f"  {i}. {step}")
    lines.append(f"参考SOP: {info['related_sop']}")
    return "\n".join(lines)


def _temperature_convert(value: float, from_u: str, to_u: str) -> str:
    if from_u == to_u:
        return f"{value} {from_u}"

    # Convert to Celsius first
    if from_u == "F":
        celsius = (value - 32) * 5 / 9
    elif from_u == "K":
        celsius = value - 273.15
    else:
        celsius = value

    # Convert to target
    if to_u == "F":
        result = celsius * 9 / 5 + 32
    elif to_u == "K":
        result = celsius + 273.15
    else:
        result = celsius

    return f"{value}{from_u} = {result:.1f}{to_u}"


def _power_calculate(voltage: float, current: float, pf: float = 0.85) -> str:
    power = 1.732 * voltage * current * pf / 1000
    return (
        f"三相功率计算:\n"
        f"  电压: {voltage}V, 电流: {current}A, 功率因数: {pf}\n"
        f"  有功功率 P = {power:.2f} kW\n"
        f"  视在功率 S = {1.732 * voltage * current / 1000:.2f} kVA"
    )


def _lubrication_cycle(equipment: str) -> str:
    for key, info in _LUBRICATION_SCHEDULE.items():
        if key in equipment or equipment in key:
            lines = [
                f"{key} 润滑保养周期:",
                f"  换油/脂周期: {info['周期']}",
                f"  推荐油脂: {info['油脂型号']}",
                f"  关键润滑点: {', '.join(info['关键润滑点'])}",
            ]
            return "\n".join(lines)

    types = ", ".join(_LUBRICATION_SCHEDULE.keys())
    return f"未找到「{equipment}」的润滑周期。当前支持的设备类型: {types}"


def _unit_convert(value: float, from_u: str, to_u: str) -> str:
    conversions = {
        ("MPa", "bar"): lambda v: v * 10,
        ("MPa", "psi"): lambda v: v * 145.038,
        ("bar", "MPa"): lambda v: v / 10,
        ("bar", "psi"): lambda v: v * 14.5038,
        ("psi", "MPa"): lambda v: v / 145.038,
        ("psi", "bar"): lambda v: v / 14.5038,
        ("mm", "cm"): lambda v: v / 10,
        ("mm", "m"): lambda v: v / 1000,
        ("cm", "mm"): lambda v: v * 10,
        ("cm", "m"): lambda v: v / 100,
        ("m", "mm"): lambda v: v * 1000,
        ("m", "cm"): lambda v: v * 100,
        ("inch", "mm"): lambda v: v * 25.4,
        ("inch", "cm"): lambda v: v * 2.54,
        ("mm", "inch"): lambda v: v / 25.4,
        ("cm", "inch"): lambda v: v / 2.54,
        ("L_min", "m3_h"): lambda v: v * 0.06,
        ("m3_h", "L_min"): lambda v: v / 0.06,
    }

    key = (from_u, to_u)
    if key in conversions:
        result = conversions[key](value)
        return f"{value} {from_u} = {result:.2f} {to_u}"
    else:
        return f"不支持 {from_u} → {to_u} 的换算。支持的换算组合: {', '.join(f'{a}→{b}' for a, b in conversions.keys())}"


def get_tool_descriptions() -> str:
    """Generate a plain-text tool list for system prompt injection."""
    lines = ["可用工具:"]
    for tool in TOOL_DEFINITIONS:
        fn = tool["function"]
        lines.append(f"  - {fn['name']}: {fn['description']}")
    return "\n".join(lines)
