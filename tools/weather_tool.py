"""通过 Open-Meteo 查询地点当前天气的业务工具。"""

from datetime import date, datetime, timedelta
from typing import Dict, Optional, Union

import requests

from tool_registry import ToolRegistry


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_DAYS = 16
RECENT_PAST_DAYS = 7

WEATHER_CODES = {
    0: "晴",
    1: "大致晴朗",
    2: "局部多云",
    3: "阴",
    45: "有雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "中等毛毛雨",
    55: "强毛毛雨",
    56: "轻微冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "轻微冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "小阵雨",
    81: "中等阵雨",
    82: "强阵雨",
    85: "小阵雪",
    86: "强阵雪",
    95: "雷暴",
    96: "伴有小冰雹的雷暴",
    99: "伴有大冰雹的雷暴",
}


def get_weather(arguments: Dict[str, object]) -> str:
    """查询城市当前天气或指定日期的天气。

    不提供 date 时返回当前实时天气；提供 YYYY-MM-DD 日期时返回该日天气摘要。
    近期过去日期使用 Forecast API，较早历史日期使用 Historical Weather API；
    未来日期使用 Forecast API，支持范围以接口实际返回为准（最多约 16 天）。
    """
    location = arguments.get("location")
    if not isinstance(location, str) or not location.strip():
        raise ValueError("location 必须是非空城市名称")

    requested_date = arguments.get("date")
    target_date: Optional[date] = None
    today = datetime.now().astimezone().date()
    if requested_date is not None:
        if not isinstance(requested_date, str):
            raise ValueError("date 必须是 YYYY-MM-DD 格式或常见相对日期")
        requested_date = requested_date.strip().lower()
        # 允许模型直接传相对日期，也允许它按 prompt 中的本机日期换算成 ISO 日期。
        relative_dates = {
            "今天": 0,
            "today": 0,
            "明天": 1,
            "tomorrow": 1,
            "后天": 2,
            "yesterday": -1,
            "昨天": -1,
            "前天": -2,
        }
        if requested_date in relative_dates:
            target_date = today + timedelta(days=relative_dates[requested_date])
        else:
            try:
                target_date = date.fromisoformat(requested_date)
            except ValueError as exc:
                raise ValueError(
                    "date 必须是 YYYY-MM-DD 格式，例如 2026-12-24"
                ) from exc
            if target_date.isoformat() != requested_date:
                raise ValueError(
                    "date 必须使用 YYYY-MM-DD 格式，例如 2026-12-24"
                )
        if target_date < date(1940, 1, 1):
            raise ValueError("历史天气数据最早支持 1940-01-01")

    # 天气 API 使用坐标查询，所以先用地理编码 API 搜索用户提供的城市名。
    place_data = _get_json(
        GEOCODING_URL,
        {
            "name": location.strip(),
            "count": 1,
            "language": "zh",
            "format": "json",
        },
    )
    results = place_data.get("results", [])
    if not isinstance(results, list):
        raise RuntimeError("地理编码服务返回的地点列表格式无效")
    if not results:
        return f"没有找到地点“{location}”，请尝试补充国家或地区。"

    place = results[0]
    if not isinstance(place, dict):
        raise RuntimeError("地理编码服务返回的地点信息格式无效")

    latitude = place.get("latitude")
    longitude = place.get("longitude")
    if (
        not isinstance(latitude, (int, float))
        or isinstance(latitude, bool)
        or not isinstance(longitude, (int, float))
        or isinstance(longitude, bool)
    ):
        raise RuntimeError("地理编码服务没有返回有效经纬度")

    city = place.get("name", location)
    region = place.get("admin1")
    country = place.get("country")
    place_name = ", ".join(
        part for part in (city, region, country) if isinstance(part, str) and part
    )

    # 没有指定日期时保持旧行为：调用 current 字段获取此刻天气。
    if target_date is None:
        current_data = _get_json(
            WEATHER_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "precipitation,weather_code,wind_speed_10m"
                ),
                "timezone": "auto",
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
                "precipitation_unit": "mm",
            },
        )
        current = current_data.get("current")
        if not isinstance(current, dict):
            raise RuntimeError("天气服务没有返回当前天气数据")
        return _format_current_weather(place_name, current)

    if target_date < today - timedelta(days=RECENT_PAST_DAYS):
        # Forecast API 只提供近期历史；更早的日期改用历史天气归档接口。
        daily_data = _get_json(
            ARCHIVE_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
                "start_date": target_date.isoformat(),
                "end_date": target_date.isoformat(),
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_sum,wind_speed_10m_max"
                ),
                "timezone": "auto",
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
                "precipitation_unit": "mm",
            },
        )
    else:
        # Forecast API 可返回过去 7 天以及最多 16 天的预报。
        # 请求完整窗口后，从 daily.time 中取用户指定的那一天。
        daily_data = _get_json(
            WEATHER_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_sum,precipitation_probability_max,"
                    "wind_speed_10m_max"
                ),
                "past_days": RECENT_PAST_DAYS,
                "forecast_days": FORECAST_DAYS,
                "timezone": "auto",
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
                "precipitation_unit": "mm",
            },
        )

    daily = daily_data.get("daily")
    if not isinstance(daily, dict):
        raise RuntimeError("天气服务没有返回每日天气数据")
    times = daily.get("time")
    if not isinstance(times, list):
        raise RuntimeError("天气服务返回的每日日期列表格式无效")
    try:
        day_index = times.index(target_date.isoformat())
    except ValueError:
        return (
            f"天气服务暂时没有“{place_name}”在 {target_date.isoformat()} 的数据。"
            f"预报通常最多提供未来 {FORECAST_DAYS} 天；"
            "历史数据可能有发布时间延迟。"
        )

    return _format_daily_weather(place_name, target_date, daily, day_index)


def _format_current_weather(place_name: str, current: Dict[str, object]) -> str:
    """把当前天气 API 返回字段整理成工具结果文本。"""
    weather_code = current.get("weather_code")
    description = _weather_description(weather_code)
    return (
        f"地点：{place_name}\n"
        f"天气：{description}\n"
        f"气温：{current.get('temperature_2m')} °C"
        f"（体感 {current.get('apparent_temperature')} °C）\n"
        f"湿度：{current.get('relative_humidity_2m')}%\n"
        f"降水：{current.get('precipitation')} mm\n"
        f"风速：{current.get('wind_speed_10m')} km/h\n"
        "数据来源：Open-Meteo"
    )


def _format_daily_weather(
    place_name: str,
    target_date: date,
    daily: Dict[str, object],
    day_index: int,
) -> str:
    """从 daily 字段数组中取同一日期的数据并格式化。"""
    weather_code = _daily_value(daily, "weather_code", day_index)
    temperature_max = _daily_value(daily, "temperature_2m_max", day_index)
    temperature_min = _daily_value(daily, "temperature_2m_min", day_index)
    precipitation = _daily_value(daily, "precipitation_sum", day_index)
    precipitation_probability = _daily_value(
        daily, "precipitation_probability_max", day_index
    )
    wind_speed = _daily_value(daily, "wind_speed_10m_max", day_index)

    result = [
        f"地点：{place_name}",
        f"日期：{target_date.isoformat()}",
        f"天气：{_weather_description(weather_code)}",
        f"最高气温：{temperature_max} °C",
        f"最低气温：{temperature_min} °C",
        f"降水量：{precipitation} mm",
        f"最大风速：{wind_speed} km/h",
    ]
    if isinstance(precipitation_probability, (int, float)):
        result.append(f"最大降水概率：{precipitation_probability}%")
    result.append("数据来源：Open-Meteo")
    return "\n".join(result)


def _daily_value(
    daily: Dict[str, object],
    variable: str,
    day_index: int,
) -> object:
    """读取 daily 中某个变量对应指定日期的数组值。"""
    values = daily.get(variable)
    if not isinstance(values, list) or day_index >= len(values):
        return None
    return values[day_index]


def _weather_description(code: object) -> str:
    """将 Open-Meteo 的 WMO 天气代码转换为中文描述。"""
    if isinstance(code, int) and not isinstance(code, bool):
        return WEATHER_CODES.get(code, "未知天气")
    return "未知天气"


def _get_json(
    url: str,
    parameters: Dict[str, Union[str, int, float]],
) -> Dict[str, object]:
    """发送限时 GET 请求，并确认响应可以解码为 JSON 对象。"""
    try:
        response = requests.get(url, params=parameters, timeout=15)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"天气服务请求失败：{exc}") from exc

    try:
        result = response.json()
    except ValueError as exc:
        raise RuntimeError("天气服务返回了无效 JSON") from exc
    if not isinstance(result, dict):
        raise RuntimeError("天气服务返回的数据格式无效")
    return result


def register_weather_tool(registry: ToolRegistry) -> None:
    """向注册表添加 get_weather 工具及其参数约定。"""
    registry.register(
        name="get_weather",
        description=(
            "查询指定城市当前或某个日期的天气。可用 location 指定城市；"
            "date 可选，格式为 YYYY-MM-DD，省略时查询当前实时天气。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "城市名称，例如“上海”或“Paris, France”。",
                },
                "date": {
                    "type": "string",
                    "description": (
                        "可选日期，格式 YYYY-MM-DD；省略时查询当前天气。"
                        "用户说“明天”等相对日期时，按当前日期换算。"
                    ),
                },
            },
            "required": ["location"],
            "additionalProperties": False,
        },
        handler=get_weather,
    )
