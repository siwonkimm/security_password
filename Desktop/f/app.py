import io
import json
import math
import re
from datetime import date, datetime
from typing import Optional, Tuple

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

# ---------------------------------------------------------
# 1. 페이지 기본 설정 및 와이드 UI 스타일
# ---------------------------------------------------------
st.set_page_config(
    page_title="내 주변 0원·만원의 행복 문화산책 코스 메이커",
    page_icon="🎨",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 1.2rem;
        max-width: 1440px;
    }
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px 16px;
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #64748b;
        margin-bottom: 2px;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
    }
    .badge-free {
        background: #dcfce7;
        color: #166534;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .badge-cheap {
        background: #dbeafe;
        color: #1e40af;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .badge-paid {
        background: #f1f5f9;
        color: #475569;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .badge-warn {
        background: #fef3c7;
        color: #92400e;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. 즉시 테스트·캡처용 내장 샘플 데이터셋
#    (비정형 요금 문자열, 동일 장소 중복 행사, 종료 행사, 좌표 결측치 포함)
# ---------------------------------------------------------
def get_sample_dataframe() -> pd.DataFrame:
    sample_rows = [
        {
            "CODENAME": "전시/미술",
            "GUNAME": "중구",
            "TITLE": "서울 디자인 & 빛의 조형 특별전",
            "PLACE": "동대문디자인플라자(DDP) 뮤지엄",
            "STRTDATE": "2026-11-01",
            "END_DATE": "2027-01-31",
            "IS_FREE": "유료",
            "USE_FEE": "성인 8천원 / 청소년 5천원",
            "LAT": "37.5665",
            "LOT": "127.0092",
            "ORG_LINK": "https://ddp.or.kr",
        },
        {
            "CODENAME": "축제-문화/예술",
            "GUNAME": "중구",
            "TITLE": "DDP 겨울 야간 미디어아트 산책",
            "PLACE": "동대문디자인플라자(DDP) 어울림광장",
            "STRTDATE": "2026-11-20",
            "END_DATE": "2026-12-31",
            "IS_FREE": "무료",
            "USE_FEE": "무료 관람 (별도 예약 없음)",
            "LAT": "37.5665",
            "LOT": "127.0092",
            "ORG_LINK": "https://ddp.or.kr",
        },
        {
            "CODENAME": "클래식",
            "GUNAME": "종로구",
            "TITLE": "정오의 천원 마티네 콘서트",
            "PLACE": "세종문화회관 체임버홀",
            "STRTDATE": "2026-11-15",
            "END_DATE": "2026-12-28",
            "IS_FREE": "유료",
            "USE_FEE": "전석 천원 (1인 2매 한정)",
            "LAT": "37.5725",
            "LOT": "126.9756",
            "ORG_LINK": "https://www.sejongpac.or.kr",
        },
        {
            "CODENAME": "전시/미술",
            "GUNAME": "종로구",
            "TITLE": "한국 현대 수묵화와 도시 풍경전",
            "PLACE": "세종문화회관 미술관",
            "STRTDATE": "2026-11-10",
            "END_DATE": "2027-01-15",
            "IS_FREE": "유료",
            "USE_FEE": "전석 10,000원 (8세 이상)",
            "LAT": "37.5725",
            "LOT": "126.9756",
            "ORG_LINK": "https://www.sejongpac.or.kr",
        },
        {
            "CODENAME": "전시/미술",
            "GUNAME": "중구",
            "TITLE": "서소문 본관 상설 컬렉션: 도시의 기억",
            "PLACE": "서울시립미술관 서소문본관",
            "STRTDATE": "2026-10-01",
            "END_DATE": "2027-02-28",
            "IS_FREE": "무료",
            "USE_FEE": "무료",
            "LAT": "37.5641",
            "LOT": "126.9738",
            "ORG_LINK": "https://sema.seoul.go.kr",
        },
        {
            "CODENAME": "콘서트",
            "GUNAME": "동대문구",
            "TITLE": "청량 어쿠스틱 인디 뮤직 나이트",
            "PLACE": "동대문구 문화회관 소극장",
            "STRTDATE": "2026-11-25",
            "END_DATE": "2026-12-20",
            "IS_FREE": "유료",
            "USE_FEE": "전석 만원",
            "LAT": "37.5898",
            "LOT": "127.0472",
            "ORG_LINK": "https://culture.seoul.go.kr",
        },
        {
            "CODENAME": "교양/강좌",
            "GUNAME": "동대문구",
            "TITLE": "겨울 약초 향기 주머니 & 한방차 체험",
            "PLACE": "서울한방진흥센터",
            "STRTDATE": "2026-11-18",
            "END_DATE": "2026-12-30",
            "IS_FREE": "유료",
            "USE_FEE": "참가비 5,000원",
            "LAT": "37.5806",
            "LOT": "127.0384",
            "ORG_LINK": "https://kmedi.ddm.go.kr",
        },
        {
            "CODENAME": "축제-전통/역사",
            "GUNAME": "종로구",
            "TITLE": "운현궁 겨울 한옥 달빛 산책",
            "PLACE": "운현궁 앞마당",
            "STRTDATE": "2026-11-22",
            "END_DATE": "2026-12-27",
            "IS_FREE": "무료",
            "USE_FEE": "입장료 무료",
            "LAT": "126.9860",  # 실제 공공데이터에서 흔히 발생하는 위·경도 뒤바뀜 예시
            "LOT": "37.5760",
            "ORG_LINK": "https://www.unhyungung.or.kr",
        },
        {
            "CODENAME": "전시/미술",
            "GUNAME": "성동구",
            "TITLE": "성수 폐공장 사운드 & 설치미술전",
            "PLACE": "성수 문화예술마당",
            "STRTDATE": "2026-11-12",
            "END_DATE": "2027-01-10",
            "IS_FREE": "유료",
            "USE_FEE": "일반 1만 5천원",
            "LAT": "37.5446",
            "LOT": "127.0442",
            "ORG_LINK": "https://culture.seoul.go.kr",
        },
        {
            "CODENAME": "국악",
            "GUNAME": "중구",
            "TITLE": "남산골 한옥마을 주말 창작국악 무대",
            "PLACE": "남산골한옥마을 천우각",
            "STRTDATE": "2026-11-05",
            "END_DATE": "2026-12-29",
            "IS_FREE": "무료",
            "USE_FEE": "0원 (선착순 자유석)",
            "LAT": "37.5592",
            "LOT": "126.9944",
            "ORG_LINK": "https://www.hanokmaeul.or.kr",
        },
        {
            "CODENAME": "연극",
            "GUNAME": "종로구",
            "TITLE": "대학로 소극장 청춘 단막극 페스티벌",
            "PLACE": "마로니에공원 다목적홀",
            "STRTDATE": "2026-11-28",
            "END_DATE": "2026-12-24",
            "IS_FREE": "유료",
            "USE_FEE": "예매 9,000원 / 현장 12,000원",
            "LAT": "37.5803",
            "LOT": "127.0029",
            "ORG_LINK": "https://culture.seoul.go.kr",
        },
        {
            "CODENAME": "전시/미술",
            "GUNAME": "마포구",
            "TITLE": "문화비축기지 친환경 건축 아카이브전",
            "PLACE": "문화비축기지 T6 커뮤니티센터",
            "STRTDATE": "2026-11-01",
            "END_DATE": "2027-01-20",
            "IS_FREE": "무료",
            "USE_FEE": "무료관람",
            "LAT": None,  # 좌표 결측치 예외 처리 확인용 예시
            "LOT": None,
            "ORG_LINK": "https://parks.seoul.go.kr",
        },
        {
            "CODENAME": "축제-시민화합",
            "GUNAME": "송파구",
            "TITLE": "석촌호수 가을 단풍 음악회 (종료 행사 예시)",
            "PLACE": "석촌호수 수변무대",
            "STRTDATE": "2026-10-01",
            "END_DATE": "2026-10-25",  # 이미 종료된 과거 행사 예시
            "IS_FREE": "무료",
            "USE_FEE": "무료",
            "LAT": "37.5085",
            "LOT": "127.1002",
            "ORG_LINK": "https://culture.seoul.go.kr",
        },
    ]
    return pd.DataFrame(sample_rows)


# ---------------------------------------------------------
# 3. 데이터 로드 함수 (Open API & CSV 인코딩/컬럼 자동 호환)
# ---------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_seoul_open_api(api_key: str, max_rows: int = 300) -> pd.DataFrame:
    url = f"http://openapi.seoul.go.kr:8088/{api_key.strip()}/json/culturalEventInfo/1/{max_rows}/"
    resp = requests.get(url, timeout=12)
    resp.raise_for_status()
    payload = resp.json()

    if "culturalEventInfo" not in payload:
        msg = payload.get("RESULT", {}).get("MESSAGE", "API 응답 형식을 확인해 주세요.")
        raise ValueError(f"서울열린데이터광장 API 오류: {msg}")

    rows = payload["culturalEventInfo"].get("row", [])
    return pd.DataFrame(rows)


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    raw_bytes = uploaded_file.getvalue()
    for enc in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV 파일 인코딩(UTF-8 또는 CP949)을 읽을 수 없습니다.")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Open API 영문 컬럼명과 CSV 다운로드 한글 컬럼명을 공통 스키마로 통합합니다."""
    col_aliases = {
        "CODENAME": ["CODENAME", "분류", "장르분류명"],
        "GUNAME": ["GUNAME", "자치구", "구명"],
        "TITLE": ["TITLE", "공연/행사명", "행사명", "제목"],
        "PLACE": ["PLACE", "장소", "공연장소"],
        "STRTDATE": ["STRTDATE", "시작일", "시작일자"],
        "END_DATE": ["END_DATE", "종료일", "종료일자"],
        "IS_FREE": ["IS_FREE", "유무료", "유무료구분"],
        "USE_FEE": ["USE_FEE", "이용요금", "관람료", "요금"],
        "LAT": ["LAT", "위도(Y좌표)", "위도", "Y좌표"],
        "LOT": ["LOT", "경도(X좌표)", "경도", "X좌표"],
        "ORG_LINK": ["ORG_LINK", "문화포털상세URL", "홈페이지 주소", "상세URL"],
    }

    standardized = pd.DataFrame()
    for target_col, candidates in col_aliases.items():
        matched = next((c for c in candidates if c in df.columns), None)
        standardized[target_col] = df[matched] if matched else None
    return standardized


# ---------------------------------------------------------
# 4. 핵심 전처리 로직 (정규표현식 요금 추출 · 좌표 보정 · 분위기 분류)
# ---------------------------------------------------------
def parse_fee_krw(is_free_val, use_fee_val) -> Optional[int]:
    """
    비정형 이용요금 문자열('전석 10,000원', '성인 5천원', '1만 5천원', '전석 만원' 등)에서
    정규표현식으로 최저 기준 관람 금액(원)을 정수로 추출합니다.
    """
    is_free_str = "" if pd.isna(is_free_val) else str(is_free_val).strip()
    fee_text = "" if pd.isna(use_fee_val) else str(use_fee_val).strip()

    if is_free_str == "무료":
        return 0
    if fee_text in ("무료", "0원", "무료관람", "입장료 무료", "전석 무료"):
        return 0

    work = fee_text
    extracted = []

    # 1) '1만 5천원', '2만3천원' 복합 단위 처리
    for m in re.finditer(r"(\d+)\s*만\s*(\d+)\s*천\s*원?", work):
        extracted.append(int(m.group(1)) * 10000 + int(m.group(2)) * 1000)
    work = re.sub(r"(\d+)\s*만\s*(\d+)\s*천\s*원?", " ", work)

    # 2) '1만원', '1.5만 원' 처리
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*만\s*원?", work):
        extracted.append(int(float(m.group(1)) * 10000))
    work = re.sub(r"(\d+(?:\.\d+)?)\s*만\s*원?", " ", work)

    # 3) 숫자 없는 단독 '만원' ('전석 만원' 등) 처리
    if re.search(r"(?<![0-9.])만\s*원", work):
        extracted.append(10000)
        work = re.sub(r"(?<![0-9.])만\s*원", " ", work)

    # 4) '5천원', '8천 원' 처리
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*천\s*원?", work):
        extracted.append(int(float(m.group(1)) * 1000))
    work = re.sub(r"(\d+(?:\.\d+)?)\s*천\s*원?", " ", work)

    # 5) 숫자 없는 단독 '천원' ('전석 천원' 등) 처리
    if re.search(r"(?<![0-9.])천\s*원", work):
        extracted.append(1000)
        work = re.sub(r"(?<![0-9.])천\s*원", " ", work)

    # 6) '10,000원', '5000원' 일반 숫자+원 단위 처리 ('8세 이상', '1인' 등 오탐 방지)
    for m in re.finditer(r"(\d{1,3}(?:,\d{3})+|\d+)\s*원", work):
        extracted.append(int(m.group(1).replace(",", "")))

    if extracted:
        return min(extracted)
    if "무료" in fee_text:
        return 0
    return None


def validate_and_fix_seoul_coords(lat_val, lot_val) -> Tuple[Optional[float], Optional[float], str]:
    """결측치를 검사하고 위도(37.x)와 경도(127.x)가 뒤바뀐 행을 자동 교정합니다."""
    try:
        lat = float(str(lat_val).strip())
        lon = float(str(lot_val).strip())
        if math.isnan(lat) or math.isnan(lon):
            return None, None, "좌표 결측"
    except (ValueError, TypeError):
        return None, None, "좌표 결측"

    # 서울·수도권 유효 범위 검사
    if 37.0 <= lat <= 38.2 and 126.5 <= lon <= 127.6:
        return lat, lon, "정상"
    # LAT에 경도(126~127), LOT에 위도(37~38)가 잘못 입력된 경우 자동 스왑
    if 37.0 <= lon <= 38.2 and 126.5 <= lat <= 127.6:
        return lon, lat, "위·경도 뒤바뀜 자동교정"

    return None, None, "범위 외 좌표"


def classify_vibe(codename: str) -> str:
    quiet_categories = {"전시/미술", "클래식", "독주/독창회", "교양/강좌"}
    if str(codename).strip() in quiet_categories:
        return "혼자 조용히 전시·클래식"
    return "친구와 야외 축제·공연"


def preprocess_events(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(raw_df).copy()
    df["CODENAME"] = df["CODENAME"].fillna("기타").astype(str).str.strip()
    df["GUNAME"] = df["GUNAME"].fillna("서울시").astype(str).str.strip()
    df["TITLE"] = df["TITLE"].fillna("제목 미상 행사").astype(str).str.strip()
    df["PLACE"] = df["PLACE"].fillna("장소 정보 없음").astype(str).str.strip()
    df["USE_FEE_RAW"] = df["USE_FEE"].fillna("").astype(str).str.strip()
    df["IS_FREE_RAW"] = df["IS_FREE"].fillna("").astype(str).str.strip()
    df["ORG_LINK"] = df["ORG_LINK"].fillna("https://culture.seoul.go.kr").astype(str).str.strip()

    # 날짜 파싱 (YYYY-MM-DD 앞 10자리 기준 안전 변환)
    df["START_DT"] = pd.to_datetime(df["STRTDATE"].astype(str).str.slice(0, 10), errors="coerce").dt.date
    df["END_DT"] = pd.to_datetime(df["END_DATE"].astype(str).str.slice(0, 10), errors="coerce").dt.date

    # 정규표현식 요금 파싱
    df["PARSED_FEE"] = [
        parse_fee_krw(free_v, fee_v)
        for free_v, fee_v in zip(df["IS_FREE_RAW"], df["USE_FEE_RAW"])
    ]

    def format_fee_label(fee_num: Optional[int]) -> str:
        if fee_num is None:
            return "요금 상세확인"
        if fee_num == 0:
            return "무료 (0원)"
        return f"{fee_num:,}원"

    df["FEE_LABEL"] = df["PARSED_FEE"].apply(format_fee_label)

    # 위·경도 검증 및 자동 보정
    coord_results = [validate_and_fix_seoul_coords(lat, lot) for lat, lot in zip(df["LAT"], df["LOT"])]
    df["CLEAN_LAT"] = [r[0] for r in coord_results]
    df["CLEAN_LON"] = [r[1] for r in coord_results]
    df["COORD_STATUS"] = [r[2] for r in coord_results]
    df["HAS_COORD"] = df["CLEAN_LAT"].notna() & df["CLEAN_LON"].notna()

    # 분위기 태그 매핑
    df["VIBE_TAG"] = df["CODENAME"].apply(classify_vibe)
    df = df.reset_index(drop=True)
    df["EVENT_ID"] = df.index.astype(int)

    # 동일 좌표 중복 행사 원형 분산(Spider Offset) 계산 (DDP·세종문화회관 등 마커 겹침 방지)
    df["DISPLAY_LAT"] = df["CLEAN_LAT"]
    df["DISPLAY_LON"] = df["CLEAN_LON"]
    df["SAME_SPOT_COUNT"] = 1

    valid_mask = df["HAS_COORD"]
    coord_groups = df[valid_mask].groupby(
        [df.loc[valid_mask, "CLEAN_LAT"].round(4), df.loc[valid_mask, "CLEAN_LON"].round(4)]
    ).groups

    for _, idx_list in coord_groups.items():
        count = len(idx_list)
        if count >= 2:
            df.loc[idx_list, "SAME_SPOT_COUNT"] = count
            radius = 0.00032
            for k, row_idx in enumerate(idx_list):
                angle = (2 * math.pi * k) / count
                df.loc[row_idx, "DISPLAY_LAT"] = df.loc[row_idx, "CLEAN_LAT"] + radius * math.sin(angle)
                df.loc[row_idx, "DISPLAY_LON"] = df.loc[row_idx, "CLEAN_LON"] + radius * math.cos(angle)

    return df


# ---------------------------------------------------------
# 5. Leaflet 지도 렌더링 컴포넌트 (카드 선택 시 포커스 & 자동 팝업 연동)
# ---------------------------------------------------------
def render_leaflet_map(filtered_df: pd.DataFrame, selected_id: Optional[int]) -> None:
    map_rows = filtered_df[filtered_df["HAS_COORD"]].copy()

    markers_payload = []
    center_lat, center_lon, zoom_level = 37.5685, 126.9950, 12

    for _, row in map_rows.iterrows():
        fee = row["PARSED_FEE"]
        if fee == 0:
            color = "#10b981"  # 초록: 무료
        elif fee is not None and fee <= 10000:
            color = "#2563eb"  # 파랑: 1만 원 이하
        else:
            color = "#64748b"  # 회색: 1만 원 초과/미상

        is_selected = selected_id is not None and int(row["EVENT_ID"]) == int(selected_id)
        if is_selected:
            center_lat = float(row["DISPLAY_LAT"])
            center_lon = float(row["DISPLAY_LON"])
            zoom_level = 16

        period_str = f"{row['START_DT'] or ''} ~ {row['END_DT'] or ''}"
        link = row["ORG_LINK"] if str(row["ORG_LINK"]).startswith(("http://", "https://")) else "https://culture.seoul.go.kr"

        markers_payload.append(
            {
                "id": int(row["EVENT_ID"]),
                "title": row["TITLE"],
                "place": row["PLACE"],
                "gu": row["GUNAME"],
                "category": row["CODENAME"],
                "fee_label": row["FEE_LABEL"],
                "raw_fee": row["USE_FEE_RAW"] or row["IS_FREE_RAW"],
                "period": period_str,
                "lat": float(row["DISPLAY_LAT"]),
                "lon": float(row["DISPLAY_LON"]),
                "color": color,
                "selected": is_selected,
                "spot_count": int(row["SAME_SPOT_COUNT"]),
                "link": link,
            }
        )

    if selected_id is None and len(markers_payload) > 0:
        center_lat = sum(m["lat"] for m in markers_payload) / len(markers_payload)
        center_lon = sum(m["lon"] for m in markers_payload) / len(markers_payload)

    markers_json = json.dumps(markers_payload, ensure_ascii=False)

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        html, body {{ margin: 0; padding: 0; height: 100%; font-family: -apple-system, BlinkMacSystemFont, "Pretendard", sans-serif; }}
        #map {{ width: 100%; height: 530px; border-radius: 14px; border: 1px solid #e2e8f0; box-sizing: border-box; }}
        .legend-box {{
          background: rgba(255, 255, 255, 0.94);
          padding: 8px 12px;
          border-radius: 10px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.12);
          font-size: 12px;
          line-height: 1.6;
          color: #1e293b;
        }}
        .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
        .popup-wrap {{ min-width: 220px; line-height: 1.45; }}
        .popup-title {{ font-weight: 700; font-size: 14px; color: #0f172a; margin-bottom: 4px; }}
        .popup-meta {{ font-size: 12px; color: #475569; margin-bottom: 3px; }}
        .popup-btn {{
          display: inline-block; margin-top: 6px; padding: 5px 10px;
          background: #0f172a; color: #ffffff !important; text-decoration: none;
          border-radius: 6px; font-size: 12px; font-weight: 600;
        }}
      </style>
    </head>
    <body>
      <div id="map"></div>
      <script>
        const markersData = {markers_json};
        const map = L.map('map').setView([{center_lat}, {center_lon}], {zoom_level});

        // 샌드박스 iframe 환경에서도 차단 없이 선명하게 렌더링되는 CartoDB Voyager 타일 사용
        L.tileLayer('https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png', {{
          maxZoom: 19,
          attribution: '&copy; OpenStreetMap &copy; CARTO'
        }}).addTo(map);

        function escapeHtml(str) {{
          return String(str || '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;');
        }}

        let selectedMarker = null;

        markersData.forEach(item => {{
          const marker = L.circleMarker([item.lat, item.lon], {{
            radius: item.selected ? 12 : 8,
            fillColor: item.color,
            color: item.selected ? '#0f172a' : '#ffffff',
            weight: item.selected ? 3 : 2,
            opacity: 1,
            fillOpacity: 0.92
          }}).addTo(map);

          const spotNotice = item.spot_count > 1
            ? `<div class="popup-meta" style="color:#b45309;font-weight:600;">※ 동일 장소 동시 진행 (${{item.spot_count}}건 분산 표시됨)</div>`
            : '';

          const popupHtml = `
            <div class="popup-wrap">
              <div class="popup-title">${{escapeHtml(item.title)}}</div>
              <div class="popup-meta">📍 ${{escapeHtml(item.gu)}} · ${{escapeHtml(item.place)}}</div>
              <div class="popup-meta">🗓️ ${{escapeHtml(item.period)}}</div>
              <div class="popup-meta">💰 <b>${{escapeHtml(item.fee_label)}}</b> <span style="color:#94a3b8;">(원본: ${{escapeHtml(item.raw_fee)}})</span></div>
              ${{spotNotice}}
              <a class="popup-btn" href="${{encodeURI(item.link)}}" target="_blank" rel="noopener noreferrer">공식 안내 페이지 이동 ↗</a>
            </div>
          `;

          marker.bindPopup(popupHtml);
          if (item.selected) {{
            selectedMarker = marker;
          }}
        }});

        if (selectedMarker) {{
          setTimeout(() => {{ selectedMarker.openPopup(); }}, 150);
        }}

        const legend = L.control({{ position: 'bottomleft' }});
        legend.onAdd = function() {{
          const div = L.DomUtil.create('div', 'legend-box');
          div.innerHTML = `
            <div><b>요금 구간 범례</b></div>
            <div><span class="dot" style="background:#10b981;"></span>무료 (0원)</div>
            <div><span class="dot" style="background:#2563eb;"></span>1만 원 이하 소액</div>
            <div><span class="dot" style="background:#64748b;"></span>1만 원 초과 · 기타</div>
          `;
          return div;
        }};
        legend.addTo(map);
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=542)


# ---------------------------------------------------------
# 6. 사이드바: 데이터 소스 선택 및 맞춤 산책 필터
# ---------------------------------------------------------
if "selected_event_id" not in st.session_state:
    st.session_state.selected_event_id = None

with st.sidebar:
    st.header("📂 데이터 소스 설정")
    data_mode = st.radio(
        "데이터 불러오기 방식",
        options=[
            "내장 샘플 데이터 (즉시 실행)",
            "서울시 문화행사 CSV 업로드",
            "서울열린데이터광장 Open API",
        ],
    )

    raw_df = None
    if data_mode == "서울시 문화행사 CSV 업로드":
        uploaded_csv = st.file_uploader(
            "서울시 문화행사 정보 CSV 파일 선택",
            type=["csv"],
            help="서울열린데이터광장(data.seoul.go.kr)에서 내려받은 CSV(UTF-8/CP949)를 그대로 올리면 됩니다.",
        )
        if uploaded_csv is not None:
            try:
                raw_df = read_uploaded_csv(uploaded_csv)
                st.success(f"CSV 로드 완료 ({len(raw_df):,}건)")
            except Exception as err:
                st.error(str(err))
        else:
            st.info("파일 업로드 전까지는 내장 샘플 데이터로 화면을 미리 보여줍니다.")

    elif data_mode == "서울열린데이터광장 Open API":
        api_key_input = st.text_input(
            "서울열린데이터광장 인증키 입력",
            type="password",
            placeholder="예: 4c6a72...",
        )
        fetch_count = st.slider("불러올 최대 행사 수", min_value=50, max_value=500, value=200, step=50)
        if api_key_input:
            try:
                with st.spinner("실시간 문화행사 데이터를 불러오는 중..."):
                    raw_df = fetch_seoul_open_api(api_key_input, fetch_count)
                st.success(f"Open API 실시간 연동 완료 ({len(raw_df):,}건)")
            except Exception as err:
                st.error(str(err))
        else:
            st.info("인증키 입력 전까지는 내장 샘플 데이터로 동작합니다.")

    if raw_df is None:
        raw_df = get_sample_dataframe()

    df_all = preprocess_events(raw_df)

    st.divider()
    st.header("🎯 맞춤 문화산책 필터")

    exclude_expired = st.toggle("이미 종료된 과거 행사 숨기기", value=True)
    ref_today = date.today()

    gu_options = ["전체"] + sorted(df_all["GUNAME"].dropna().unique().tolist())
    selected_gu = st.selectbox("자치구 선택", options=gu_options)

    budget_choice = st.radio(
        "예산 범위",
        options=["0원·만원의 행복 (1만 원 이하)", "무료 행사만 (0원)", "전체 요금 보기"],
        index=0,
    )

    vibe_choice = st.radio(
        "산책 분위기",
        options=["전체", "혼자 조용히 전시·클래식", "친구와 야외 축제·공연"],
        index=0,
    )

    if st.button("🔄 지도 선택 초기화", use_container_width=True):
        st.session_state.selected_event_id = None
        st.rerun()


# ---------------------------------------------------------
# 7. 조건 필터링 적용
# ---------------------------------------------------------
filtered = df_all.copy()

if exclude_expired:
    filtered = filtered[filtered["END_DT"].isna() | (filtered["END_DT"] >= ref_today)]

if selected_gu != "전체":
    filtered = filtered[filtered["GUNAME"] == selected_gu]

if budget_choice == "무료 행사만 (0원)":
    filtered = filtered[filtered["PARSED_FEE"] == 0]
elif budget_choice == "0원·만원의 행복 (1만 원 이하)":
    filtered = filtered[filtered["PARSED_FEE"].notna() & (filtered["PARSED_FEE"] <= 10000)]

if vibe_choice != "전체":
    filtered = filtered[filtered["VIBE_TAG"] == vibe_choice]

# 선택된 행사가 현재 필터 결과에 없으면 포커스 해제
if (
    st.session_state.selected_event_id is not None
    and st.session_state.selected_event_id not in filtered["EVENT_ID"].values
):
    st.session_state.selected_event_id = None


# ---------------------------------------------------------
# 8. 상단 헤더 & 전처리 요약 지표(KPI)
# ---------------------------------------------------------
st.markdown("### 🎨 내 주변 '0원·만원의 행복' 문화산책 코스 메이커")
st.caption(
    "서울시 문화행사 정보 공개 데이터셋 기반 · 정규표현식 비정형 요금 정제 및 동일 장소 중복 마커 양방향 연동 프로토타입"
)

k1, k2, k3, k4 = st.columns(4)
free_cnt = int((filtered["PARSED_FEE"] == 0).sum())
cheap_cnt = int(((filtered["PARSED_FEE"] > 0) & (filtered["PARSED_FEE"] <= 10000)).sum())
overlap_cnt = int((filtered["SAME_SPOT_COUNT"] >= 2).sum())

with k1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">조건 부합 문화행사</div>'
        f'<div class="kpi-value">{len(filtered):,}건</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">무료 관람 (0원)</div>'
        f'<div class="kpi-value">{free_cnt:,}건</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">1만 원 이하 소액 행사</div>'
        f'<div class="kpi-value">{cheap_cnt:,}건</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">동일 장소 중복 분산 처리</div>'
        f'<div class="kpi-value">{overlap_cnt:,}건</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------
# 9. 메인 16:9 좌우 분할 화면 (좌: 지도 / 우: 양방향 연동 카드 리스트)
# ---------------------------------------------------------
col_map, col_cards = st.columns([1.35, 1.0], gap="medium")

with col_map:
    render_leaflet_map(filtered, st.session_state.selected_event_id)

with col_cards:
    st.markdown(f"**📋 맞춤 행사 목록 ({len(filtered)}건)** — *카드의 위치 버튼을 누르면 지도가 즉시 이동합니다*")
    card_box = st.container(height=500)

    with card_box:
        if filtered.empty:
            st.warning("선택한 조건에 맞는 문화행사가 없습니다. 좌측 필터 범위를 넓혀 보세요.")
        else:
            for _, row in filtered.iterrows():
                ev_id = int(row["EVENT_ID"])
                fee_val = row["PARSED_FEE"]

                if fee_val == 0:
                    badge_html = '<span class="badge-free">무료 (0원)</span>'
                elif fee_val is not None and fee_val <= 10000:
                    badge_html = f'<span class="badge-cheap">{row["FEE_LABEL"]}</span>'
                else:
                    badge_html = f'<span class="badge-paid">{row["FEE_LABEL"]}</span>'

                spot_html = (
                    f' <span class="badge-warn">동일장소 {int(row["SAME_SPOT_COUNT"])}건</span>'
                    if row["SAME_SPOT_COUNT"] >= 2
                    else ""
                )
                coord_warn_html = (
                    ' <span class="badge-warn">좌표 미제공(목록 안내)</span>'
                    if not row["HAS_COORD"]
                    else ""
                )

                with st.container(border=True):
                    st.markdown(
                        f"{badge_html}{spot_html}{coord_warn_html} &nbsp; "
                        f"<small style='color:#64748b;'>{row['GUNAME']} · {row['CODENAME']}</small>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**{row['TITLE']}**")
                    st.caption(
                        f"📍 {row['PLACE']}  |  🗓️ {row['START_DT'] or '-'} ~ {row['END_DT'] or '-'}\n\n"
                        f"원본 요금 표기: `{row['USE_FEE_RAW'] or row['IS_FREE_RAW']}`"
                    )

                    btn_c1, btn_c2 = st.columns(2)
                    with btn_c1:
                        if row["HAS_COORD"]:
                            is_curr = st.session_state.selected_event_id == ev_id
                            btn_label = "✅ 지도 포커스 중" if is_curr else "📍 지도에서 위치 보기"
                            if st.button(btn_label, key=f"focus_{ev_id}", use_container_width=True):
                                st.session_state.selected_event_id = ev_id
                                st.rerun()
                        else:
                            st.button("좌표 없음 (장소명 참고)", key=f"no_coord_{ev_id}", disabled=True, use_container_width=True)

                    with btn_c2:
                        link_url = (
                            row["ORG_LINK"]
                            if str(row["ORG_LINK"]).startswith(("http://", "https://"))
                            else "https://culture.seoul.go.kr"
                        )
                        st.link_button("공식 안내 이동 ↗", url=link_url, use_container_width=True)


# ---------------------------------------------------------
# 10. 과제 '중간 과정' 증빙용 전처리 검수 테이블 (접기/펼치기)
# ---------------------------------------------------------
with st.expander("🔍 [중간 구현 과정 검수] 원본 비정형 요금 텍스트 → 정규표현식 정제 및 좌표 보정 결과 보기"):
    st.caption(
        "과제 제출 시 '데이터 전처리 전·후 비교' 캡처 자료로 활용할 수 있는 실제 파이프라인 처리 결과입니다."
    )
    audit_cols = [
        "TITLE",
        "GUNAME",
        "IS_FREE_RAW",
        "USE_FEE_RAW",
        "PARSED_FEE",
        "FEE_LABEL",
        "COORD_STATUS",
        "SAME_SPOT_COUNT",
        "END_DT",
    ]
    audit_df = df_all[audit_cols].rename(
        columns={
            "TITLE": "행사명",
            "GUNAME": "자치구",
            "IS_FREE_RAW": "원본 유무료",
            "USE_FEE_RAW": "원본 이용요금(USE_FEE)",
            "PARSED_FEE": "추출 금액(원)",
            "FEE_LABEL": "정제 라벨",
            "COORD_STATUS": "좌표 검증 결과",
            "SAME_SPOT_COUNT": "동일장소 행사 수",
            "END_DT": "종료일",
        }
    )
    st.dataframe(audit_df, use_container_width=True, hide_index=True)