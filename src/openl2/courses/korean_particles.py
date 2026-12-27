"""Context features for ambiguous Korean oblique and coordinating particles.

These are positive cues, not a default reading of every noun. For example,
봄에 and 학교에 have the same case tag. The head noun, the predicate and
the quantity following the particle distinguish a time, a location and a
rate. Return no feature when there is insufficient evidence.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .korean_word_forms import contracted_dative

if TYPE_CHECKING:
    from .linguistic_analysis import AnalysisToken


_STOP = re.compile(r"[?!。？！\n]|(?<!\d)\.|\.(?!\d)")
_TIME = frozenset("""
오늘 내일 모레 어제 그제 그저께 전날 다음날 그날 훗날 아침 새벽 오전 낮 점심 정오 오후 저녁 밤 자정 한밤중
주말 평일 평소 방학 휴가 일요일 월요일 화요일 수요일 목요일 금요일 토요일 휴일 공휴일 연휴 추석 명절 설날
크리스마스 새해 생일 기념일 어버이날 어린이날 봄 여름 가을 겨울 장마철 아까 이전 과거 예전 현재 미래 당일
작년 올해 내년 연초 연말 월말 주초 학기 초 말 처음 다음 나중 최근 지난번 저번 이번 다음번 그때 이때 저때
오랜만 오래간만 한참 도중 동시 한때 만 정각 반 시각 요새 요즘 초반 후반 중순 말일 당초 마지막
지난주 지난달 지난밤 지난해 지난봄 지난여름 지난가을 지난겨울 이번주 이번달 다음주 다음달 동안 중 그다음 날 그전 그후 이후 어젯밤 첫날
내후년 내달 연내 금년 요번 무렵 순식간 순간 한순간 중반 하반기 상반기 전반기 후반기
여름철 봄철 가을철 겨울철 휴가철 초봄 초여름 초가을 초겨울 올봄 올여름 올가을 올겨울 현대 옛날
식전 식후 평상시 야간 새벽녘 일몰 일출 종전 그사이 설 보름 이듬해 첫해 그해
직전 직후 오늘날 장날 시간대 시점 시기 한때 월초 학기말 기간
""".split())
_UNIT = frozenset("시 분 초 시간 일 달 개월 년 주 월 해 세기 주일 분기 년대".split())
_NUM_TIME = re.compile(r"^(?:[0-9]+|[일이삼사오유육칠팔구시십백천]+)(?:시|분|초|일|년|월|주|시간|세기|개월|년대)$")
_RATES = frozenset("개 명 장 벌 권 사람 분 그릇 잔 병 송이 자루 통 봉지 상자 마리 대 쌍 켤레 인분 회 번 하루 주일 일주일 주 달 년 시간 개월".split())
_AMOUNT = frozenset("명 개 권 번 살 회 리터 원 미터 킬로미터 센티미터 킬로그램 그램 퍼센트 잔 장 대 벌 마리 가지 층".split())
_STATIONARY = frozenset("""
있 없 살 계시 서 남 머물 거주 놓이 붙 달리 걸리 적히 쓰이 보이 표시 나타나 비치 펼쳐지 피 모이 나오 담기 실리 남아있
묵 자라 포함 꽂히 끼이 새겨지 묶이 갇히 잠기 쌓이 붙어있 고이 기록되 보관되 놓여있 적혀있
""".split())
_MOVE = frozenset("""
가 오 가다 들어가 들어오 나가 나오 떠나 돌아오 돌아가 올라가 올라오 내려가 내려오 찾아가 찾아오 지나가 건너가
건너오 다니 데려오 데려가 걸어가 걸어오 뛰어가 뛰어오 모시 다녀오 걷 뛰 달리 흐르 날아가 옮기 이동 도착 떠나
향하 향 방문 통하 이사 이민 움직이 넘어지 돌 돌리 데리 가져오 가져가 보내 부치 옮겨가 실어가 운반 출발 출근 퇴근
이동 출국 귀국 귀가 입학 유학 여행 유입 여행하 들어서 들르 지나 건너 밀 내려 보내 타 옮겨 놓 넣 붙이 던지 몰
""".split())
_PLACE = frozenset("""
앉 서 모이 달 붙이 세우 놓 두 놓아두 걸 담 넣 넣어두 넣어놓 끼 끼우 맞추 바르 심 짓 올리 쌓 빠지 떨어지 도착
버리 싣 주차 지각 적 쓰 그리 메모 표시 기록 남기 올려놓 뿌리 보내 던지 얹 저장 저금 입금 옮기 가져다주 내리
담그 붙이 신청 내 제출 싸 내놓 올려두 두 두고가 숨기 주 드리 말리 넣어주 담아주 예약 받아쓰
매달 집어넣 박 들여놓 더해지 내보내 던져넣 쏟아지 걸어두 끼워넣
맡기 등록 꽂 부착 첨부 씌우 널 깔 펴 게시 보관 입력 연결 옮겨놓 태우 내려놓 더하 추가
""".split())
_TARGET = frozenset("""
전화 연락 문의 참여 참가 출석 참석 가입 합격 도전 지원 기부 취직 진학 취업 필요 중요 적합 어울리 알맞 적당 관심
기여 이용 성공 실패 찬성 반대 도움 익숙 해당 맞 반응 불만 대답 적용 집중 활용 대비 동의 비교 불리 유리 관련
적응 만족 의존 의지 실망 반하 응답 응하 요청 답 몰두 익숙하 주의 전념 기울이 몰입
소홀 서투르 간섭 주목 속하 공감 예민 감사드리 해롭 맞서 집중 반발 공헌 이바지
""".split())
_SURFACE = frozenset("""
손 발 머리 무릎 어깨 발꿈치 발등 손가락 얼굴 뺨 피부 귀 입 입술 목 등 눈 바닥 판 난간 벽 기둥 문턱 문 책상 나무
의자 바위 천 땅 모래 땅바닥 지붕 천장 가지 바늘 옷 셔츠 선반 식탁 가방 등받이 담장 벤치 창문 침대 유리
옆 위 아래 밑 앞 뒤 바깥 안쪽 안 곳 끝
""".split())
_RECORD = frozenset("""
종이 편지 신문 책 초대장 안내문 게시판 카드 메모지 종이쪽지 화면 칠판 사진 그림 파일 안내 기록 계획
목록 기사 글 앨범 서류 안내판 표지 표 빈칸 빈자리 쪽지 일기 일기장 지도 설문지 시험지 신청서 수첩
승차권 이력서 이메일 근무표 기록지 보고서 간판 계획표 일정표 결과 글자 바탕 이름 줄 글씨 명단
문자 메시지 답장 소설 문서 증명서 인계장 그래프 속담 대화방 누리집 홈페이지 서명란
기억 내용 정답 답 문장 자료
""".split())
_INSTITUTION = frozenset("""
학교 은행 도서관 체육관 기관 학원 문화원 안내소 병원 회사 가게 공공기관 경찰서 관리실 박물관
고객센터 안내실 주민센터 주민회 시청 구청 대사관 식당 센터 우체국 영사관 모임 동아리 방송부 사무실
집안 경비실 연구원 연구소 지점 대학교 본사 출판사
""".split())
_TRANSIT = frozenset("버스 시내버스 시외버스 마을버스 지하철 전철 열차 기차 택시 자동차 차 승용차 배 비행기 자전거 오토바이 트럭 엘리베이터 고속철도 대중교통".split())
_LANGUAGE = frozenset("한국어 영어 한국말 우리말 일본어 중국어 외국어 언어 한글 한자 모국어 독일어 프랑스어".split())
_CONTACT = frozenset("문자 메시지 전화 전화기 휴대폰 이메일 메일 편지 우편 인터넷 온라인 팩스".split())
_MEDIA = _LANGUAGE | _CONTACT | frozenset("말 글 방송 라디오 영상 비디오 사진 그림".split())
_TOOLS = frozenset("""
도구 연필 붓 펜 볼펜 만년필 가위 칼 카메라 컴퓨터 열쇠 손 발 손가락 오른손 왼손 양손 손수건 냄비 프라이팬 망치 막대기
지우개 휴대폰 휴대전화 끈 바늘 집게 걸레 세제 비누 드라이어 전자레인지 기계 기구 측정기 줄자 버튼 리모컨
망원경 현미경 화장지 손끝 도끼 바가지 맨눈
""".split())
_DISRUPTION = frozenset("사고 교통사고 강풍 태풍 폭설 바람 비 눈 폭우 고장 혼잡 지연 파업 공사 실수 문제 사정 사유 이유 잘못 피로 과로 화재 산불 홍수 지진 가뭄 원인".split())
_RESULT = frozenset("""
바꾸 바뀌 정하 정 변경 고치 고쳐쓰 교환 갈아입 갈아신 갈아타 나누 자르 접 나뉘 변 변하 자라 늘 늘어나 줄 줄어들 높이 올리
내리 낮추 선정 선택 만들 미루 당기 앞당기 연기 늦추 조정 수정 앞당겨지 옮겨지 확대 축소 커지 합치 구분 분류
""".split())
_COMPARED = frozenset("같 똑같 다르 비슷 비슷하 닮 비교 똑같이 차이 반대 정반대 반대되 동일 대조 일치 어울리 맞".split())
_PARTNER = frozenset("""
같이 함께 만나 통화 전화 싸우 이야기 말하 놀 사귀 데이트 결혼 약속 협력 상의 의논 다투 나누
대화 의사소통 소통 화해 교환 연락 면담 상담 악수 인사 경쟁 합의 협의 계약 협상 인터뷰 충돌 동행 동행하
""".split())
_PERSON = re.compile(r"(?:친구|선생님|아버지|아빠|어머니|엄마|동생|형|누나|언니|오빠|가족|할머니|할아버지|씨|선배|후배|교수|아들|딸|부모님|배우|직원|기자|사람|손님|동료|애인|남편|아내|아이|우리|너|저|나|친척|님)(?:들)?$")


def _pred(word: AnalysisToken) -> str:
    parts = word.morphemes
    if not parts:
        return ""
    if len(parts) > 1 and parts[0].form == "더" and parts[1].tag == "XSV" and parts[1].form == "하":
        return "더하"
    if parts[0].tag.split("-")[0] in {"VV", "VA", "VX", "VCN"}:
        return parts[0].form
    if (len(parts) > 1 and parts[0].tag == "XR" and parts[1].tag.startswith(("VA", "VV"))):
        return parts[0].form
    if len(parts) > 1 and parts[1].tag.split("-")[0] in {"XSV", "XSA"}:
        return parts[0].form
    if len(parts) > 1 and parts[0].tag == "NNG" and parts[1].tag.startswith("VV") and parts[1].start == parts[0].end:
        # A single compound verb, e.g. 한턱+내+ㄹ게요.
        return parts[0].form + parts[1].form
    if len(parts) > 1 and parts[0].form == "함께" and parts[1].form == "하" and parts[1].tag in {"VV", "XSV"}:
        return "함께하"
    return ""


def _measurement(word: AnalysisToken) -> bool:
    return bool(word.morphemes and (word.morphemes[0].tag in {"NR", "SN"}
                or word.morphology.get("NativeNumber") or word.morphemes[0].form in {"몇", "얼마", "하나"}))


def _separation(after: list[AnalysisToken]) -> bool:
    """A distance from a reference point, as distinct from a physical fall."""
    for i, word in enumerate(after):
        if _pred(word) != "떨어지":
            continue
        degree = any(t.text in {"얼마나", "멀리", "가까이", "조금", "좀"} or _measurement(t)
                     or t.text.endswith("미터") for t in after[:i])
        # Compare 얼마나 떨어져 있어요? with 얼마나 떨어졌어요?
        # The latter may concern a drop in price or performance.
        return degree and (
            word.text == "떨어져" and i + 1 < len(after)
            and _pred(after[i + 1]) in {"있", "살", "지내"}
            or word.text == "떨어진"
        )
    return False


def _temporal(noun: str, previous: AnalysisToken | None) -> bool:
    if _NUM_TIME.fullmatch(noun) or noun in _TIME or noun.endswith(("요일", "시간", "시대", "시절", "때", "학기")):
        return True
    if noun in {"전", "후"}:
        return True
    if noun in {"뒤", "앞", "내", "안", "이내"} and previous:
        if noun in {"안", "이내", "내"} and previous.text in {"오늘", "금일", "올해", "기간", "기한", "며칠"}:
            # 오늘 안에 is a deadline, unlike 교실 안에 (location)
            # or 가방 안에 (destination or location).
            return True
        if (previous.text in _UNIT | {"일주일", "하루", "이틀", "사흘", "나흘", "닷새", "엿새", "이레", "여드레",
                                     "아흐레", "열흘", "열나흘", "날", "보름"}
                or _NUM_TIME.fullmatch(previous.text)):
            return True
        if noun == "뒤":
            # 문 뒤 spatially locates something. 문을 닫은 뒤 and
            # 모임 뒤 mark the next event in a sequence.
            return (previous.text in {"그", "잠시", "얼마", "식사", "수업", "회의", "모임", "공연", "퇴근", "출근", "청혼",
                                      "면접", "발표", "승진", "입금", "승인", "교육", "인상", "인하", "전시", "조사"}
                    or previous.morphology.get("ETM") in {"은", "ㄴ"} and previous.morphology.get("Predicate") in {"VV", "XSV", "VX"})
    if noun in _UNIT:
        return bool(previous and (_measurement(previous) or previous.text in {"이번", "저번", "지난", "다음", "첫", "마지막"}
                or noun == "해" and previous.morphology.get("JKG")
                or (previous.morphemes and previous.morphemes[-1].tag == "ETM")))
    return False


def _record_role(noun: str, predicate: str, after: list[AnalysisToken]) -> str | None:
    """Separate putting information into a document from finding it there."""
    if noun not in _RECORD | {"옆", "오른쪽", "왼쪽", "기타", "가지"}:
        return None
    writing = {"적", "입력", "쓰", "기록", "인쇄", "표시", "그리", "띄우", "붙이", "남기", "새기", "치",
               "긋", "올리", "찍", "달", "기입", "덧붙이", "넣", "사인"}
    present = {"적히", "쓰이", "불리", "그려지", "찍히", "나타나", "실리", "나오", "남", "보이", "발표되",
               "소개되", "들어가", "나", "있", "없", "표시되", "뜨", "담기", "잘못되", "틀리", "잡히", "포함되"}
    if noun in {"기타", "가지"}:
        if any(w.text.startswith(("동그라미", "표시")) for w in after[:2]) and any(_pred(w) == "치" for w in after):
            return "Destination"
        return None
    # 승차권에 적힌 시간을 확인하다. The relative verb has its own
    # complement even when the parse points all the way to 확인하다.
    if after and after[0].morphology.get("ETM") and _pred(after[0]) in present:
        return "Position"
    if predicate in writing:
        return "Destination"
    if predicate in present:
        return "Position"
    if noun in {"옆", "오른쪽", "왼쪽"}:
        return None
    if predicate == "지우" and any(w.text.startswith(("지워졌", "지워져", "지워진")) for w in after):
        return "Position"
    if any(w.text.startswith(("적혀", "쓰여", "그려져", "표시된", "찍혀", "실려")) for w in after):
        return "Position"
    return None


def _e(noun: str, predicate: str, before: AnalysisToken | None, after: list[AnalysisToken]) -> str | None:
    if (predicate == "들" and any(w.morphemes and w.morphemes[0].form in {
        "비용", "돈", "시간", "노력", "수고", "경비", "자원", "재료", "힘",
    } for w in after[:4])):
        # 이사에 드는 돈 names the activity consuming a resource.
        # 돈이 가방에 들어요 gives the place that contains it.
        if noun not in {"안", "속", "통", "가방", "지갑", "주머니", "봉투", "상자", "손", "마음", "눈", "귀"}:
            return "Target"
    # The first measure can be an addend, a dimension, or a rate.
    # Compare 이만 원에 만 원, 가로 삼 미터에 세로 이 미터
    # and 한 시간에 두 번.
    if before and _measurement(before) and after:
        if noun in {"미터", "센티미터", "센티", "킬로미터"} and after[0].text in {"세로", "가로", "높이"}:
            if any(_pred(w) in {"더하", "합치"} for w in after[1:5]):
                return "Addition"
            return "Pairing"
        if noun in {"원", "달러", "그램", "킬로그램", "미터", "리터", "컵", "숟가락"} and any(
            _measurement(after[i - 1]) and w.morphemes and w.morphemes[0].form == noun
            and (len(w.morphemes) == 1 or w.morphemes[1].tag in {"JKO", "VCP"}
                 or w.morphemes[1].tag == "JKS" and predicate in {"들", "필요", "붙"})
            for i, w in enumerate(after[:4]) if i
        ):
            return "Addition"
    if predicate in {"더하", "곱하", "합치"} and after and any(_measurement(w) for w in after[:3]) and (
        re.fullmatch(r"[일이삼사오육칠팔구십백천만영공]+", noun) or noun.isdigit()
    ):
        return "Target" if predicate == "곱하" else "Addition"
    if predicate in {"더하", "더해지", "섞", "보태"} and noun in {
        "추측", "사실", "초록", "빨강", "파랑", "노랑", "금액", "가격", "월급", "요금", "기본급", "점수",
    }:
        return "Addition"
    if noun.endswith("무늬") and any(w.text.startswith(("바탕", "배경")) for w in after[:3]):
        return "Pairing"
    if after and after[0].morphemes and after[0].morphemes[0].form == "관심" and predicate in {"있", "없", "많", "적"}:
        return "Target"
    if predicate == "적":
        # 적다 can be a quantity (사람이 적다) or an action
        # (종이에 이름을 적다). The noun on the left is not diagnostic.
        governor = next((w for w in after if _pred(w) == predicate), None)
        if governor and governor.morphemes[0].tag.startswith("VV"):
            return "Destination"
    if (after and _pred(after[0]) in {"대하", "관하"}
            and re.fullmatch(r"(?:대|관)(?:한|(?:해|하여)(?:서)?(?:는|도|만)?)", after[0].text)):
        return "About"
    if noun in {"때문", "대", "따름"} or (after and _pred(after[0]) in {"대하", "따르", "의하", "관하", "비하"}):
        return None
    if noun == "마음" and predicate == "들":
        # This belongs to 마음에 들다. There is no movement into a place.
        return None
    if noun == "해" and predicate == "태어나":
        return "Time"
    if noun == "장" and predicate in {"칠", "그리", "쓰", "인쇄"} and before and _measurement(before):
        return "Destination"
    if noun in {"입구", "옆", "안", "뒤", "앞", "밑", "아래", "위", "근처"} and after and not predicate:
        # Elliptical noun-phrase lists: 안에 책, 옆에 욕실.
        if not any(_pred(w) for w in after) and any(w.morphemes and w.morphemes[-1].tag in {"NNG", "NNP"} for w in after):
            return "Position"
    if noun in {"학교", "팀", "동네", "마을", "회사", "가족", "지역", "기관", "나라"} and predicate == "돌":
        return "Position"
    if noun in {"얼굴", "무대", "마을", "거리", "행사장", "몸", "볼"} and predicate == "돌" and any(
        w.text.startswith(("생기", "활기", "기운", "웃음", "미소", "혈색", "홍조")) for w in after
    ):
        return "Position"
    if noun in {"학년", "대학교", "학교", "고등학교", "중학교", "대학"} and after and after[0].text.startswith("재학"):
        return "Position"
    if noun in {"입구", "가게", "영업소", "홈페이지", "누리집", "기관", "병원", "센터"} and any(
        w.text.startswith(("신청을", "신고를", "주문을", "접수를", "문의를")) for w in after[:2]
    ):
        return "Target"
    if noun == "질문" and predicate in {"나타나", "답", "대답", "응답"}:
        return "Target"
    if noun in {"구역", "구간", "지역", "차로"} and predicate in {"진입", "진입하", "들어가", "들어오"}:
        return "Destination"
    if noun == "모임" and any(_pred(w) in {"오", "가"} for w in after):
        return "Destination"
    if noun in {"나라", "정부", "교류", "외교", "정치", "교육", "업무", "관계", "생활"} and any(
        _pred(w) in {"중요", "필요", "영향", "적용"} for w in after
    ):
        return "Target"
    if noun in {"공사", "준비", "일", "사업", "작업"} and any(w.text == "필요" for w in after):
        return "Target"
    if noun in {"길", "거리", "위", "아래", "안", "옆", "집", "방", "마을", "도서관", "학교"} and any(
        _pred(w) in {"있", "없", "쌓이", "보이"} for w in after
    ) and predicate in {"읽", "팔", "대화", "놓이", "쓰"} and any(w.morphology.get("ETM") for w in after):
        return "Position"
    if noun in {"새집", "아랫집", "윗집", "욕실", "방", "천장", "바닥", "학교", "도서관", "지하실"} and any(
        _pred(w) == "새" for w in after[:3]
    ):
        return "Position"
    if noun in {"위기", "위험", "곤경", "어려움"} and predicate == "처하":
        return "Circumstance"
    if noun in {"무더위", "추위", "더위"} and after and after[0].morphology.get("JKB") == "에":
        return "Circumstance"
    if noun in {"동네", "산", "산길", "큰길", "강가", "바닷가", "공항", "항구", "바다", "길", "도로", "시내"} and (
        predicate in {"진하", "진", "짙", "끼", "깔리", "내리", "녹", "얼", "쌓이", "걷히", "멎", "쏟아지"}
        or any(_pred(w) in {"끼", "깔리", "쌓이", "걷히"} for w in after[:3])
    ) and any(w.morphemes and w.morphemes[0].form in {"안개", "눈", "비", "구름", "얼음", "소나기"} for w in after):
        return "Position"
    if noun in {"경우", "상황", "조건", "환경"} and (
        noun == "경우" or predicate in {"놓이", "처하"} or before and before.text == "이런"
    ):
        return "Circumstance"
    if noun in {"올여름", "올겨울", "시작", "중간", "식후", "식전", "지금", "생전", "철"} and predicate in {
        "복용", "먹", "시작", "끊기", "꺼내", "짧", "끝나", "생기", "차", "붐비", "거르", "놀러가", "오", "가",
    }:
        return "Time"
    if noun == "번" and before and before.text in {"한", "두", "세", "네", "몇"} and predicate in {
        "하", "끝내", "마시", "들", "옮기", "먹", "신청", "주문", "복사", "처리", "살", "사", "선택", "들어가", "들어오",
        "가", "오", "나누", "내", "읽", "이해", "제출", "받", "쓸", "쓰", "보내",
    }:
        return "Rate"
    if noun in {"박", "하나", "달러", "봉지", "그릇", "사람", "쪽", "한쪽", "번", "방"} and any(
        m.form in {"그램", "원", "회비", "달러", "입장료", "얼마"} for w in after[:5] for m in w.morphemes
    ):
        return "Rate"
    if predicate in {"쓰", "사용", "보태", "투자"} and any(
        w.morphemes and w.morphemes[0].form in {"시간", "돈", "비용", "예산", "노력", "원"}
        and w.morphemes[-1].tag == "JKO" for w in after[:3]
    ):
        # 여행에 돈을 쓰다 indicates what the money goes toward.
        return "Target"
    if noun in {"기억력", "기억", "업무", "생활비", "식비", "물음", "답", "취향", "정답", "수업", "가격", "비용",
                "기계", "언어", "교재", "사회", "환경", "사람", "원인", "결과", "문제"} and predicate in {
        "쓰", "사용", "보태", "기대", "포함", "적응", "맞", "맞추", "대응", "알맞", "따지", "어울리", "필요",
    }:
        return "Target"
    if noun in {"셔츠", "정장", "바지", "치마", "스커트", "티셔츠", "청바지", "블라우스", "재킷", "양복", "한복", "티"} and any(
        m.form in {"셔츠", "티셔츠", "바지", "청바지", "치마", "스커트", "넥타이", "구두", "모자", "운동화", "신발", "재킷", "가방", "외투"}
        for w in after[:4] for m in w.morphemes
    ) and (predicate in {"입", "신", "하", "들", "매", "어울리", "쓰", "고르"}
           or (after and after[0].morphology.get("ETM") and any(_pred(w) in {"입", "신", "걸치", "매"} for w in after[1:5]))):
        return "Pairing"
    if role := _record_role(noun, predicate, after):
        return role
    if noun in {"위", "앞", "뒤", "옆", "아래", "바닥", "자리", "손목", "땅", "그루", "얼굴", "안", "왼쪽", "속", "사이", "여기",
                "어디", "근처", "곳", "그릇", "컵", "도시락", "철사", "나무", "면"} and predicate in {
        "입", "묶", "감", "쌓", "남기", "긋", "더하", "숨", "숨기", "덜", "나누", "촬영", "올라서", "찍", "파", "뚫", "채우", "모으",
    }:
        return "Destination"
    if noun in {"동네", "복도", "밖", "입구", "앞", "옆", "위", "근처", "안", "가운데", "어디", "안쪽", "목", "자리", "바닥", "얼굴", "점", "손", "정원", "벽", "지역"} and (
        predicate in {"보이", "보", "켜지", "꺼지", "생기", "나타나", "달리", "깔리", "자리하", "떠오르", "묻", "미끄러지", "녹"}
        or after and after[0].text.startswith(("하나", "둘", "점이", "점은", "불이"))
    ):
        return "Position"
    if noun in {"병", "감기", "독감"} and predicate in {"들", "들리", "걸리"}:
        return None
    if noun in {"경기", "대회", "방송", "시합", "공연"} and predicate == "나오":
        return "Target"
    if (noun in {"미래", "성장", "건강", "발전"} and before and before.morphemes
            and before.morphemes[-1].tag == "JKG" and predicate in {"중요", "필요"}):
        # 아이의 미래에 중요하다 is about the future of the child.
        return "Target"
    if noun in _RATES and after and (before is None or _measurement(before) or noun in {"하루", "일주일"}):
        if before and _measurement(before) and any(
            any(m.form == "씩" and m.tag == "XSN" for m in w.morphemes) for w in after[:5]
        ):
            return "Rate"
        if _measurement(after[0]) and (noun not in _UNIT or after[0].text.startswith("얼마") or any(
            p.form in _AMOUNT for word in after[:3] for p in word.morphemes
        )):
            return "Rate"
    if _temporal(noun, before):
        return "Time"
    if noun == "중간" and predicate in {"끊기", "그만두", "취소", "포기", "끝나"}:
        return "Time"
    if noun in _INSTITUTION | {"어디", "팀", "부서", "곳"} and predicate in {
        "물어보", "묻", "확인", "항의", "상담", "신고", "보고", "알리", "전하", "전달", "추천", "접수",
        "주문", "신청", "요청", "공급", "알려주",
    }:
        return "Target"
    if noun in {"수업", "공연", "영화", "방송", "대회", "회의", "경기", "출근", "약속"} and predicate in {
        "쓰", "사용", "이용", "늦", "출연", "결석", "빠지", "등장",
    }:
        return "Target"
    if noun in {"난방", "공사", "공부", "준비", "이사", "여행", "유지", "설치"} and predicate in {"들", "들어가", "소요"}:
        return "Target"
    if noun in {"계획", "의견", "보도", "정책", "결정", "안건", "요구", "요청", "주장"} and (
        predicate in {"항의", "합치", "반영", "응하"} or after and after[0].text in {"동의", "반대", "찬성"}
    ):
        return "Target"
    if noun in {"쪽", "수준", "상태", "정답"} and predicate == "가깝":
        return "Target"
    if noun in {"명", "건", "원", "퍼센트"} and predicate == "달하":
        return "Target"
    if predicate in {"미치", "끼치"} and any(w.text.startswith(("영향", "피해", "불편", "손해")) for w in after):
        return "Target"
    if noun in {"여기", "거기", "저기", "어디", "이쪽", "저쪽", "그쪽"} and predicate in {"대", "닿", "기대"}:
        return "Destination"
    if noun in _SURFACE:
        if predicate in {"묻", "매달리", "걸리", "깔리", "쌓이", "열리", "생기", "번지", "들리", "서리", "끼이"}:
            return "Position"
        if predicate in {"묻히", "닿", "부딪히", "부딪치", "대", "기대", "올라서", "내려앉", "묶", "매", "쏟"}:
            return "Destination"
    if noun in {"안", "속", "통", "가방", "손", "세트", "비용", "공과금", "가격", "요금", "소시지", "상자", "안쪽"} and predicate == "들":
        return "Position"
    if noun in {"물", "소금물", "기름", "국물", "우유"} and predicate in {"데치", "삶", "불리", "재우", "담그", "씻"}:
        return "Position"
    if noun in {"물", "바다", "강", "호수", "강물", "수영장"} and predicate in {"뛰어들", "빠뜨리", "던지", "들어가"}:
        return "Destination"
    if (noun in {"소리", "목소리", "소음", "천둥", "비명", "폭발", "소식", "생각", "소문", "거짓말"}
            and predicate in {"깨", "일어나", "놀라", "시달리", "안심", "속", "설레", "당황"}
            or noun in {"물", "차", "햇볕", "불", "기름", "어디", "냄비", "다리미"} and predicate == "데"
            or noun == "양심" and predicate == "찔리"
            or noun in {"가시", "바늘", "칼", "못", "파편"} and predicate in {"찔리", "베이", "다치"}
            or noun in {"술", "맥주", "소주"} and predicate == "취하"):
        return "Cause"
    if noun == "중간" and predicate in {"쉬", "멈추", "서", "기다리"}:
        return "Position"
    if predicate == "흐르" and any(w.text.endswith(("강이", "강도", "강물이")) for w in after):
        return "Position"
    if predicate in {"많", "적"} and not (after and after[0].text.startswith(("관심", "불만"))):
        return "Position"
    if noun in {"그림", "사진", "종이", "벽", "층", "책상", "방", "식탁", "가게", "거리", "술집", "옆", "옆방"} and any(
        _pred(w) in {"있", "없", "보이"} for w in after
    ) and after and _pred(after[0]) not in _MOVE:
        if (not predicate or predicate in {"말", "있", "없"}
                or any(w.morphemes and w.morphemes[-1].tag == "ETM" and _pred(w) == predicate for w in after)):
            return "Position"
    if noun in _DISRUPTION and any(_pred(w) in {"취소", "지연", "중단", "연기"} for w in after):
        return "Cause"
    if noun in {"덕분", "덕택", "탓"} or (noun in _DISRUPTION | {"물"} and predicate in {
        "젖", "흔들리", "떨어지", "넘어지", "밀리", "지연", "미끄러지", "열리", "닫히", "쓰러지", "취소",
    }):
        return "Cause"
    if after and after[0].morphemes and after[0].morphemes[0].form == "관심":
        return "Target"
    if predicate in _TARGET:
        return "Target"
    if noun in _SURFACE | {"측면", "표지판", "모서리", "의자", "방", "자리", "옆방", "전시실", "천막", "마당",
                            "줄", "공원", "사진", "기계", "마을", "현장", "주머니", "창"} and predicate in {
        "눕", "자", "끌", "끌리", "박히", "새", "덮이", "전시", "비치", "흩어지", "쌓이", "섞이", "뜨", "멈추",
    }:
        return "Position"
    if noun in {"어디", "끝", "땅", "교내", "전국", "현장", "마을", "공원"} and predicate == "만들":
        return "Destination"
    if noun in {"운동장", "정원", "위치", "지점", "자리"} and after and after[0].text == "점":
        return "Position"
    if noun in {"무대", "오른쪽", "왼쪽", "광장"} and predicate == "나타내" and any(
        w.text.startswith("모습") for w in after[:2]
    ):
        return "Position"
    if noun in {"한곳", "한자리", "근처", "주변", "앞", "현장", "광장"} and predicate in {"모으", "모이", "모여들"}:
        return "Destination"
    if noun in {"방", "침대", "옆", "자리", "안", "위", "앞", "바닥", "기둥", "선반", "옷", "판자", "줄", "칠판", "표지판", "문"} and predicate in {
        "들이", "박", "세우", "매달", "부딪치", "칠", "재우", "주저앉", "끼어들", "올라서", "내려앉", "빼놓",
    }:
        return "Destination"
    if ((noun in {"밥솥", "냄비", "컵", "통", "그릇", "프라이팬", "병"} and predicate in {"붓", "두르", "덜"})
            or noun in {"전시장", "경기장", "극장", "공연장"} and predicate == "입장"
            or noun in _TRANSIT and predicate == "올라타"
            or predicate in {"정착", "이르"} and noun in {"도시", "마을", "고장", "쉼터", "바다", "정상"}
            or noun in {"무대", "판", "지붕", "단상"} and predicate == "오르"):
        return "Destination"
    if noun == "나라" and predicate == "팔":
        return "Destination"
    if noun in {"방", "교실", "옆방", "가방", "안", "유리", "안경", "차", "신발", "등산복"} and predicate == "차" and any(
        w.text.startswith(("습기", "물기", "김이")) for w in after
    ):
        return "Position"
    if (predicate == "들" and (noun in {"손", "양손"} or any(w.text.startswith("단풍") for w in after))
            or predicate == "나" and noun in {"얼굴", "손", "이마", "등", "피부", "몸"}
            or predicate in {"오", "그치", "내리"} and any(
                w.text in {"비가", "눈이", "비는", "눈은", "소나기가"} for w in after
            )):
        return "Position"
    if predicate in {"많", "적", "가득하"} and noun in {"식탁", "방", "교실", "가방", "거리", "집", "시장", "책상", "길"}:
        return "Position"
    if noun in {"종이", "편지", "신문", "책", "초대장", "안내문", "게시판", "카드"} and any(
        w.text.startswith(("잘못됐", "잘못되", "틀렸", "적혀", "쓰여")) for w in after
    ):
        return "Position"
    if noun == "안" and predicate in {"입", "신", "끼"}:
        return "Position"
    if predicate in {"나", "고이", "맺히"} and any(
        w.morphemes and w.morphemes[0].form in {"구멍", "얼룩", "상처", "흠", "눈물", "땀"}
        and w.morphemes[-1].tag in {"JKS", "JX"} for w in after[:3]
    ):
        return "Position"
    if predicate == "묻히" and noun in {"옷", "부분", "셔츠", "수건", "행주", "걸레"}:
        return "Destination"
    if predicate == "쓰" and noun in {"끝", "위", "아래", "옆", "밑", "처음"}:
        return "Destination"
    if predicate == "함께하" and noun in {"행사", "회의", "활동", "모임", "여행"}:
        return "Target"
    if predicate in {"만들", "묻히", "설치"} and noun in {"안", "앞", "옆", "자리", "집", "학교", "가게", "시장", "칫솔", "손"}:
        return "Destination"
    if predicate in {"찌", "볶", "튀기", "끓이", "굽", "익히"} and noun in {"냄비", "그릇", "오븐", "프라이팬", "기름", "불", "물"}:
        return "Position"
    if predicate in {"서", "앉", "모이"} and not any(_pred(w) == "있" for w in after):
        return "Destination"
    if predicate in _STATIONARY and not (predicate == "걸리" and noun in {"감기", "병", "독감"}):
        return "Position"
    if predicate in _MOVE | _PLACE:
        return "Destination"
    return None


def _evidence(noun: str, pred: str, after: list[AnalysisToken]) -> bool:
    """The basis of a judgment or search, as opposed to its result or medium."""
    if noun in {"바탕", "근거", "기반"} and pred not in _MOVE:
        return True
    if noun in {"이름", "번호", "주소", "제목", "날짜", "단어", "주제"}:
        return pred in {"검색", "조회", "구별", "확인", "찾"} or any(
            _pred(w) in {"검색", "찾", "조회", "구별"} for w in after[:3]
        )
    if noun in {"색", "색깔", "감각", "소리", "표정", "겉모습", "외모", "향", "눈빛", "기준", "모양", "차이", "증상"}:
        return pred in {"알", "구별", "판단", "확인", "비교", "알아보", "나누", "구분", "추측", "분류"}
    if noun in {"자료", "사진", "글", "기록", "경험", "증거", "조사", "그림", "영상", "녹음", "문장", "설명", "내용",
                "단서", "겉보기", "지식", "통계", "결과", "이론", "사실", "검사", "표", "기억", "말"}:
        judgment = {"알", "추정", "알아내", "판단", "구별", "예상", "확인", "증명", "짐작", "추측", "밝혀내"}
        # A question can intervene, e.g. 기록으로 누가 왔는지 확인하다.
        # Do not extend a clue through another independent event.
        for w in after:
            if _pred(w) in judgment:
                return True
            if w.morphology.get("EF") or w.morphology.get("EC") in {"고", "지만", "는데", "아서", "어서"}:
                return False
    return False


def _channel(noun: str, pred: str, after: list[AnalysisToken]) -> bool:
    """A language or channel can be governed by a verb or a heading."""
    if noun not in _MEDIA:
        return False
    if noun in _CONTACT:
        # 전화로 보고 and 문자로 신청 are common short instructions.
        if after and after[0].text in {"통보", "안내", "보고", "접수", "신청", "예약", "문의", "연락", "제출", "접속"}:
            return True
        if pred in {"요청", "통보", "안내", "보고", "접하", "문의드리", "연락드리", "내", "확인"}:
            return True
        for w in after:
            if _pred(w) in {"확인", "묻", "문의", "알리", "신청", "전하"}:
                return True
            if w.morphology.get("EF") or w.morphology.get("EC") in {"고", "지만", "아서", "어서"}:
                break
    if noun in _LANGUAGE and pred in {"쓰", "읽", "받아쓰", "되", "적히", "쓰이"}:
        return True
    if after and _pred(after[0]) in {"번역", "통역", "보고", "연락", "전하", "설명", "답", "말", "신청", "표현", "하"}:
        return True
    return pred in {
        "전화", "이해", "보", "배우", "표현", "말", "이야기", "주문", "신청", "예약", "연습", "따지",
        "설명", "답", "대답", "연락", "전하", "알리", "알려주", "기록", "대화", "듣", "확인", "문의", "연결", "보내", "하",
        "번역", "통역", "진행", "검색", "인사", "인사드리", "구입", "묘사", "읽", "받", "구매", "표시", "전달",
        "작성", "부탁드리", "인사하", "상담", "계약", "가입", "접수", "제출", "주고받", "그리", "대신",
    }


def _ro(noun: str, pred: str, after: list[AnalysisToken]) -> str | None:
    if noun in {"모델", "기종", "제품", "기기"} and pred in {"듣", "찍", "촬영", "재생", "인쇄", "통화"}:
        # 음악을 들을 때 이 모델로는 … uses a device. A model in
        # 모델로 일하다 has a profession, with the same spelling.
        return "Instrument"
    if _evidence(noun, pred, after):
        return "Evidence"
    # A comparison with a specified value (두 시간으로 같다) does
    # not assert the change in duration in 두 시간으로 줄었다.
    if noun in _AMOUNT | _UNIT | {"점", "도", "반", "절반", "세대", "건", "배", "회", "킬로", "살", "시간"} and pred in {
        "같", "똑같", "동일", "비슷", "싸", "비싸", "저렴", "높", "낮", "많", "적", "길", "짧", "크", "작",
    }:
        return "Figure"
    if noun in _LANGUAGE and after and after[0].text in {"어떻게", "뭐라고", "뭐라"} and any(
        _pred(w) in {"하", "말", "부르", "표현"} for w in after[1:4]
    ):
        return "Medium"
    if _channel(noun, pred, after):
        return "Medium"
    if noun in {"이름", "별명"} and pred in {"부르", "불리"}:
        return "Manner"
    if noun in {"수단", "방법"} and pred in {"연락", "전하", "알리", "보내", "대화", "통화"}:
        return "Medium"
    if noun in {"신분증", "등록증", "학생증", "교재", "자료", "상징", "교실", "연습실", "장소", "자본", "증거"} and pred in {
        "쓰", "사용", "대신", "삼", "이용", "활용", "제시", "제출",
    }:
        return "Capacity"
    if (noun in {"예", "목표", "조건", "한도", "대상", "주제", "이유", "목적", "중심", "자격"} and pred in {
        "들", "두", "삼", "하", "말", "대", "정하", "꼽", "열", "선택", "다루",
    }) or noun in {"내용", "질문", "일", "말", "제목", "문장", "설명", "이름", "것"} and pred in {"알맞", "맞", "적절", "적합", "좋"}:
        return "Capacity"
    if noun in {"것", "거"} and pred in {"알", "알려지", "보", "보이", "처리", "밝혀지", "예상", "적히", "판단", "믿", "생각"}:
        return "Classification"
    if noun in {"옷차림", "낱개", "전세", "월세", "중고", "교대", "임시", "강제", "최초", "추가", "마음속", "머릿속",
                "밤낮", "겉", "정기", "비정기", "입장", "생머리", "왕복", "편도"} and pred not in _RESULT:
        return "Manner"
    if noun in {"단위", "시간", "줄", "문장", "요일", "형태", "양식", "직선", "선", "화살표"} and pred in {
        "답", "쓰", "적", "요약", "정리", "줄이", "잇", "표시", "신청", "보내", "기재", "걸", "이어주",
    }:
        return "Manner"
    if ((noun == "번째" and pred in {"가깝", "멀", "오", "나오", "도착", "찍", "크", "작"})
            or noun == "배" and pred in {"드리", "내", "주", "받"}):
        return "Manner"
    if noun in {"흙", "쌀", "물", "모래", "솜", "나무", "돌", "콘크리트", "시멘트", "잉크"} and pred in {
        "채우", "메우", "막", "덮", "덮이", "차", "가득", "채워지",
    }:
        return "Material"
    if noun in {"고추", "멸치", "소금", "간장", "식용유", "식초", "된장", "마늘", "국물"} and pred in {"내", "끓이", "만들", "굽", "볶"}:
        return "Material"
    if noun in {"신분증", "회원증", "입장권", "주차권", "표", "제품", "실", "자", "색실", "담요", "포장지", "장", "천"} and pred in {
        "입장", "들어가", "계산", "결제", "감싸", "싸", "닦", "달", "재", "확인", "가리", "그리",
    }:
        return "Instrument"
    if noun in {"자료", "안내문", "표", "그래프", "책", "기사", "영상", "글", "작품", "책자", "동요", "장면", "시"} and pred in {
        "만들", "내", "꾸미", "바꾸", "엮", "정리",
    }:
        return "Result"
    if noun in {"것", "거", "새것", "오전", "오후", "새벽", "팀", "그룹", "날", "명", "번", "여", "남", "영", "반"} and pred in {
        "갈", "교환", "갈아주", "고르", "신청", "사", "선정", "뽑", "뽑히", "남기", "확정", "표시", "안내", "나타나", "묶", "비기",
    }:
        return "Result"
    if noun in {"부탁", "요청", "점검", "착각", "취소", "교육", "고장", "발전", "축소", "일"} and pred in {
        "전화", "문의", "문의드리", "참석", "연락", "닫", "쉬", "문제", "근심", "걱정", "겪", "바뀌",
    }:
        return "Cause"
    if pred in {"넘어가", "다가가", "이어지", "달려가", "퍼지", "몰려오", "몰리", "들어서", "되돌아가", "숨", "빠져나가", "진출", "접속"}:
        return "Direction"
    if noun in {"전국", "지역", "세계", "나라", "지방", "업계", "도시", "분야", "직종"} and pred in {"넓히", "확대", "뻗", "늘리"}:
        return "Direction"
    if noun in {"너머", "사이", "틈", "가운데", "밑"} and pred in {"기어가", "지나", "보이", "나", "비치", "펼쳐지", "타오르", "뛰어넘", "뻗"}:
        return "Direction"
    if noun in {"바이올린", "피아노", "기타", "첼로", "악기", "피리", "북"} and pred in {"켜", "치", "불", "연주", "연주하"}:
        return "Instrument"
    if pred == "내" and any(w.text in {"멋을", "멋도"} for w in after[:2]):
        return "Instrument"
    if noun.endswith(("에게", "한테", "께")) or (after and _pred(after[0]) in {"인하", "보"} and noun in _DISRUPTION):
        return None
    # The role is the speaker's classification, not a physical change
    # of state. Distinguish 친구로 여기다 from 모습이 달라지다.
    if pred in {"여기", "인정", "간주", "오해", "착각", "받아들이", "해석", "꼽", "꼽히", "평가되"}:
        return "Classification"
    if pred in {"알", "보", "느끼", "생각", "기억", "보이", "믿"} and noun in {
        "친구", "이성", "사실", "거짓", "실수", "농담", "장난", "강요", "욕", "질문", "잘못", "문제", "위협", "기회",
        "형제", "자매", "남매", "쌍둥이", "부부", "부자", "모자", "사촌", "친척", "자녀", "언니", "동생", "가족",
        "상징", "무관심", "변화", "그림자", "결과", "원인",
    }:
        return "Classification"
    if noun in {"수단", "용도", "소재", "주제", "취미", "모델", "대표", "졸업생", "자녀", "대리", "목적", "자격",
                "직원", "선수", "선생님", "교사", "강사", "통역사", "기자", "직업", "손님", "친구", "기념", "선물",
                "후식", "간식", "계약금", "보너스", "경비", "대가", "이유", "핑계", "자원", "전시용", "교재"} and pred in {
        "참여", "활동", "참가", "나오", "참석", "일", "일하", "다니", "맡", "가", "오", "쓰", "사용", "만들", "사용되",
        "삼", "살", "이용", "활용", "드리", "주", "받", "먹", "마시", "내", "내놓", "굽", "갖", "보내", "듣", "준비", "사",
    }:
        return "Capacity"
    if pred in {"일", "활동", "취직", "근무", "채용", "입사"} and noun in {
        "역사가", "작가", "의사", "회계사", "복지사", "회장", "팀장", "직원", "회원", "가수", "사무직", "정규직",
    }:
        return "Capacity"
    if noun in {"연락처", "번호", "주소", "계좌", "사무실", "경비실", "안내소", "우체국", "창구", "센터"} and pred in {
        "전화", "전화드리", "전화하", "연락", "연락드리", "이동", "보내", "받", "묻", "문의", "신청", "송금", "입금",
    }:
        return "Direction"
    if noun in {"진심", "마음", "고의", "별도", "자동", "규칙", "아침저녁", "공통", "전문", "마지막",
                "처음", "차례", "차례차례", "순서", "정식", "일시불", "할부", "대량", "흑백", "맨발", "양력", "음력",
                "무기명", "연속", "무보수", "비공개", "대규모", "소규모", "형식", "즉석", "말투", "목소리", "세트",
                "장기", "정면", "고정", "공개", "비밀", "개별", "행동", "모습", "표정", "자세", "반대"}:
        if pred not in _RESULT and not (noun == "비밀" and pred == "하"):
            return "Manner"
    if noun in {"도표", "그래프", "글자", "몸짓", "손짓", "상징", "박수", "눈빛", "노래", "콧노래", "한마디",
                "문장", "매체", "우편", "온라인", "문자", "수어", "표", "선"} and pred in {
        "전하", "보이", "나타내", "표현", "알리", "소개", "마치", "답", "정리", "말", "설명", "부르", "잇", "보내",
        "확인", "주문", "구매", "신청", "접수", "수업", "기록", "개최", "결제", "문의", "기재", "참석", "진행", "접하",
    }:
        return "Medium"
    if noun in {"카드", "현금", "수표", "장학금", "돈", "상품권", "포인트", "교통카드", "신용카드", "계좌이체"} and pred in {
        "사", "내", "결제", "드리", "주", "받", "구입", "쓰", "사용", "갚", "지불", "충당", "계산", "구매",
    }:
        return "Instrument"
    if noun in {"과식", "무관심", "부주의", "독감", "전쟁", "증가", "감소", "발전", "태풍", "공사", "화재", "파괴", "마찰", "확산"}:
        if pred not in _RESULT:
            return "Cause"
    if noun in _TRANSIT | {"자가용"} and (pred in _MOVE | {"걸리", "도착", "이용", "갈아타", "하", "직진", "왕복"} or any(
        _pred(w) in _MOVE and w.morphology.get("ETN") for w in after[:2]
    ) or any(
        w.text.startswith(("분", "시간", "정거장")) or re.fullmatch(r"\d+(분|시간|정거장)", w.text) for w in after[:2]
    )):
        return "Transport"
    if (noun in {"역", "학교", "회사", "집", "숙소", "공항", "박물관"} and
            (pred in {"전화", "연락"} or (after and re.fullmatch(r"\d+(분|시간)", after[0].text)))):
        return "Direction"
    if noun in _TOOLS or (noun == "돈" and pred in {"사", "내", "한턱내", "구입", "갚", "지불"}):
        return "Instrument"
    # A colour can specify the result of dyeing or painting. The
    # brush and the paint used for the same action are instruments.
    if pred in {"칠", "칠하", "물들", "물들이", "염색"} and (
        noun.endswith("색") or noun in {"색깔", "빨강", "노랑", "파랑", "검정", "하양"}
    ):
        return "Result"
    if pred in {"칠", "칠하", "그리", "쓰"} and noun in {"물감", "크레용", "색연필"}:
        return "Instrument"
    if noun in {"행동", "실천", "결과", "실력"} and pred in {"보이", "보여주", "증명", "표현", "입증"}:
        return "Manner"
    if noun in _DISRUPTION and pred not in _RESULT and not (noun in {"눈", "비"} and pred in {"보", "만들"}):
        return "Cause"
    if (noun in {"길", "육교", "골목", "복도", "다리", "지하도", "도로", "계단", "터널", "큰길", "통로", "방향", "차로"}
            and pred in _MOVE | {"진입", "진입하", "지나가", "달리", "돌아가", "들어오", "직진"}):
        return "Direction"
    if noun == "속" and pred in _MOVE | {"사라지", "숨", "잠기", "뛰어들", "들어가", "들어오"}:
        return "Direction"
    if noun in {"운동장", "광장", "교실", "입구", "강당", "공원", "학교", "마을", "마당"} and pred in {"모이", "모여들"}:
        return "Direction"
    if noun in {"창밖", "창문", "창", "틈", "출입문"} and pred in {"보", "보이", "내다보", "들어오", "나가", "흘러나오"}:
        return "Direction"
    if noun in {"쪽", "동쪽", "서쪽", "북쪽", "남쪽", "위", "아래", "뒤", "앞", "옆", "안", "밖", "왼쪽", "오른쪽", "반대쪽",
                "여기", "거기", "저기", "어디", "중앙", "가운데", "이쪽", "저쪽", "그쪽", "정문", "구석", "뒷문",
                "한쪽", "뒤편", "사방", "맞은편", "꼭대기", "물속", "물가", "강가", "강변"}:
        return "Direction"
    if noun in {"나무", "돌", "유리", "종이", "흙", "플라스틱", "철", "밀가루", "쌀", "콩", "채소", "배추", "된장",
                "재료", "고기", "감자", "우유", "과일", "천", "금", "은", "면", "실", "물", "달걀", "쇠고기", "보리",
                "포도", "리본", "쇠", "멸치", "잉크"} and pred in {
        "만들", "짓", "빚", "조리", "끓이", "굽", "싸", "접", "요리", "준비", "담그", "제작", "짜", "만들어지",
    }:
        return "Material"
    if noun in {"글씨", "방법", "방식", "순서", "속도", "모양", "무료", "공짜", "기준", "색깔", "표시", "크기", "차이", "기록"}:
        return "Manner"
    if noun in {"상태", "가격", "태도", "차림", "자세"} and pred not in _RESULT:
        return "Manner"
    if ((noun in {"번지", "세", "살", "시", "분", "이름", "주소"} and pred in {"쓰", "적", "기록", "신청"})
            or (noun in {"관계", "사이"} and pred == "지내")):
        return "Result"
    if (noun in {"백", "천", "절반", "하나", "둘", "셋", "명", "회", "건", "장", "원", "시간", "분", "시", "번", "배", "퍼센트"}
            and pred in {"오르", "떨어지", "합치", "줄이", "분리", "고치", "조정", "만들", "정하", "늘리", "수정"}):
        return "Result"
    if pred in _RESULT - {"만들"} or (pred in {"주", "드리", "하", "고르", "예약", "주문", "결정"} and (
        noun.endswith(("색", "복", "옷", "것", "거", "걸", "걸로", "시", "무늬", "머리", "셔츠")) or noun in {"비밀", "분식", "집", "긴팔", "반팔", "오전", "오후"}
    )):
        return "Result"
    if pred in _MOVE and noun not in _MEDIA:
        return "Direction"
    return None


def rado_role(words: list[AnalysisToken], i: int, text: str) -> str | None:
    """A lesser option, a minimum, or a concession with the same spelling.

    Both the particle and the connective can be segmented as 이/VCP
    followed by 라도/EC. Do not decide from that split alone.
    """
    word = words[i]
    if not word.text.endswith("라도") or len(word.morphemes) < 2:
        return None
    parts = word.morphemes
    if (parts[-1].tag == "JX" and parts[-1].form in {"이라도", "라도"}):
        stem = parts[:-1]
    elif (len(parts) > 2 and parts[-2].tag == "VCP" and parts[-1].tag == "EC" and parts[-1].form == "라도"):
        stem = parts[:-2]
    else:
        return None
    noun = stem[0].form
    if stem[0].tag not in {"NNG", "NNB", "NNP", "NP", "SN", "NR", "MAG"}:
        return None
    prior = _STOP.split(text[:word.start])[-1]
    tail = _STOP.split(text[word.end:])[0]
    if not tail.strip() or noun in {"누구", "어디", "무엇", "언제", "뭐", "아무", "어느", "어떤"}:
        return None
    if re.search(r"(?:^|\s)(?:어떤|어느|무슨|아무)\s*$", prior):
        return None
    if re.search(r"(?:^|\s)(?:아무리|비록|설령)(?:\s|$)", prior):
        return "Concession"
    if (noun in {"잠깐", "잠시", "지금", "당장", "하루", "한번", "조금", "조금씩", "하나", "순간", "한마디"}
            or (noun in {"명", "개", "번", "시간", "분", "초", "달", "날", "원", "장", "걸음", "잔", "사람"}
                and re.search(r"(?:^|\s)(?:한|두|세|네|[가-힣]*십|일|이|삼|[0-9]+)\s+$", prior))
            or stem[0].tag in {"NR", "SN"}):
        return "Minimum"
    if (noun in {"상식", "사실", "정반대", "전문가", "농담", "친구", "가족", "사람", "초보자", "걱정", "문제", "실수"}
            and ((i > 0 and words[i - 1].end + 1 == word.start and words[i - 1].morphemes
                  and words[i - 1].morphemes[-1].tag in {"ETM", "JKS", "JX"})
                 or re.search(r"어렵|힘들|않|없|안 되|[아어해]야|지켜|조심|차이|달라|다르|금지", tail))):
        return "Concession"
    if (re.search(r"(?:없으면|안 되면|못하면|대신|어렵다면|못 가면|없으니|못 구하면)", prior)
            or re.search(r"(?:세요|십시오|실래|할까요|줄까요|드릴|볼까|을래|자$|자[,.]|게요|좋겠|주세요|해요|어때)", tail)
            or re.search(r"한 (?:잔|끼|개|마디|장|그릇) (?:드렸|줬|보냈|권했|샀)", tail)):
        # A substitute can be proposed or offered. Leave e.g. 술이라도
        # 마셨니? (a suspicion) undecided.
        return "Alternative"
    return None


def daero_role(words: list[AnalysisToken], i: int, text: str) -> str | None:
    """Distinguish a model to follow from a trigger for the next action."""
    word = words[i]
    if not i or not word.morphemes:
        return None
    bound = word.morphemes[0]
    if bound.tag != "NNB" or bound.form != "대로":
        return None
    verb = words[i - 1]
    ending = verb.morphology.get("ETM")
    if (not verb.morphology.get("Predicate") or not verb.morphemes or verb.morphemes[-1].tag != "ETM"
            or not text[verb.end:word.start].isspace() or "\n" in text[verb.end:word.start]):
        return None
    if ending in {"ㄴ", "은", "던"}:
        return "Model"
    if ending != "는":
        return None
    before = _STOP.split(text[:verb.start])[-1]
    after = _STOP.split(text[word.end:], maxsplit=1)[0].lstrip(" ,")
    stem = _pred(verb)
    if re.match(r"(?:따라(?:서|\s)|따르|흉내|똑같이|본떠|베껴|그대로\s)", after):
        return "Model"
    if stem == "하" and re.match(r"(?:해|하|했|합)(?:\s|보|봐|세요|여|죠|다|요|라|면|고|니)", after):
        # 내가 하는 대로 해 봐 repeats the action being demonstrated.
        # 결정을 하는 대로 전화해 주세요 lacks that second action.
        return "Model"
    # Compare 허락하시는 대로 연락드리다 with 시키시는 대로 하다.
    # A reported decision can be the trigger even with a light 하다.
    if (stem == "하" and re.search(r"(?:다고|라고|자고)\s+$", before)
            and re.search(r"(?:알려|연락|전화|보내)", after)):
        return "Immediate"
    if stem in {
        "시키", "말", "말하", "지시", "가르치", "보여주", "설명", "안내", "원", "원하", "바라",
        "느끼", "생각", "듣", "선택", "좋아하", "좋아", "정하", "명령", "요청",
    } or stem == "주" and re.match(r"(?:다|모두|전부|그냥)\s+(?:먹|받|쓰|입)", after):
        return "Model"
    if stem in {
        "나", "나오", "도착", "끝나", "끝내", "마치", "그치", "받", "돌아오", "들어오", "확인", "결정",
        "허락", "승인", "완료", "준비", "밝혀지", "확정", "풀리", "돌아가", "오", "열리", "떨어지", "보내",
        "도착하", "확인되", "허락하", "끝", "해결", "파악", "정해지", "퇴근", "일어나", "만나",
    } and not re.match(r"(?:다|모두|전부)\s", after):
        return "Immediate"
    return None


def _quantity_focus(words: list[AnalysisToken], i: int, text: str, previous: AnalysisToken | None) -> str | None:
    """Amount in 몇 명이나, 세 명이나, or an alternative like 세 명이나 네 명."""
    word = words[i]
    noun = word.morphemes[0].form
    if noun != "며칠":
        if not previous or not _measurement(previous):
            return None
        if not (word.morphology.get("Classifier") or noun in _AMOUNT | _UNIT | _RATES | {"배"}):
            return None
        if i + 2 < len(words) and _measurement(words[i + 1]) and words[i + 2].morphemes:
            # The tagger also uses JX in numeric alternatives.
            if words[i + 2].morphemes[0].form == noun and not _STOP.search(text, word.end, words[i + 2].start):
                return None
        if previous.text != "몇":
            return "LargeAmount"
    # 몇 번이나 연습했어요? asks for an estimate. In 몇 번이나
    # 연습했지만 … the speaker emphasizes repeated attempts.
    for following in words[i + 1:]:
        if _STOP.search(text, word.end, following.start):
            break
        if following.text in {"?", "？"}:
            return "OpenAmount"
        for part in following.morphemes:
            if part.tag in {"EC", "EF"} and part.form in {"는지", "은지", "ᆫ지", "을지", "ᆯ지", "냐고", "느냐고"}:
                return "OpenAmount"
            if part.tag == "EC" and part.form in {"지만", "는데", "었는데", "어도", "아도"}:
                return "LargeAmount"
    return None


def focus_role(words: list[AnalysisToken], i: int, text: str) -> str | None:
    """Separate focus, choice and coordination on a nominal.

    In 아무 곳에나 the locative particle and the free-choice particle
    have independent functions. Keep CaseRole available for the former.
    """
    word = words[i]
    parts = word.morphemes
    if len(parts) < 2 or parts[-1].tag not in {"JX", "JC"}:
        return None
    focus = parts[-1].form
    if focus == "대로" and parts[-1].tag == "JX":
        # 학생은 학생대로, 교사는 교사대로 separates two groups.
        # 약속대로 refers to a prior arrangement.
        if i and words[i - 1].end + 1 == word.start:
            repeated = words[i - 1].morphemes
            if (repeated and repeated[-1].tag == "JX" and repeated[-1].form in {"은", "는", "도"}
                    and [p.form for p in repeated[:-1]] == [p.form for p in parts[:-1]]):
                return "Separate"
        return "Standard"
    if focus not in {"도", "이나", "나"} or parts[-2].tag.startswith("E"):
        return None
    previous = words[i - 1] if i and words[i - 1].end + 1 == word.start else None
    indefinite = (parts[0].form in {"아무", "아무것", "아무거"} or
                  (previous is not None and previous.text in {"아무", "아무런"}))
    if indefinite and focus == "도":
        # With 아무 the following negation is obligatory. Stop at a
        # new clause, so a later unrelated 안 does not license credit.
        for following in words[i + 1:i + 9]:
            if _STOP.search(text, word.end, following.start) or following.text in {",", "，"}:
                break
            p = following.morphemes
            if not p:
                continue
            if ((p[0].tag == "MAG" and p[0].form in {"안", "못", "없이"})
                    or _pred(following) in {"없", "않", "못하", "모르", "아니"}
                    or (p[0].form == "말" and p[0].tag == "VX")
                    or following.text == "없이"):
                return "Negative"
            if p[-1].tag in {"EF", "EC"} and p[-1].form not in {"지", "어", "아", "여"}:
                break
        return "Unlicensed"
    if focus in {"이나", "나"}:
        if indefinite:
            return "FreeChoice"
        if parts[-1].tag == "JX":
            if parts[0].tag == "NP" and parts[0].form in {"누구", "어디", "무엇"}:
                return "Inclusive"
            return _quantity_focus(words, i, text, previous)
    return None


_OPEN_QUOTE = {"’": "‘", "”": "“", "」": "「", "』": "『", "〉": "〈", "》": "《", '"': '"', "'": "'"}


def quotation_start(text: str, token: AnalysisToken) -> int | None:
    """The opening mark of a balanced quote directly before this word."""
    if not token.start:
        return None
    end = token.start - 1
    opener = _OPEN_QUOTE.get(text[end])
    if not opener:
        return None
    start = text.rfind(opener, 0, end)
    if start < 0:
        return None
    inner = text[start + 1:end].strip()
    return start if inner and "\n" not in inner and text[end] not in inner else None


def quoted_host(text: str, token: AnalysisToken) -> str | None:
    """Return the quoted nominal for a separately tokenized postposition.

    In ‘금’은 the word 은 is a JX, not silver. Keep each token at its
    own offsets. Do not infer a particle just from the written syllable.
    """
    start = quotation_start(text, token)
    # A stand-alone passage label (가)를 is also a nominal. Parenthetic
    # glosses following a word do not determine the particle on that word.
    # Keep this out of quotation_start: a label cannot be direct speech.
    if start is None and token.start >= 3:
        label = text[token.start - 3:token.start]
        if (re.fullmatch(r"\([가나다라마바사아자차카타파하]\)", label)
                and (token.start == 3 or not text[token.start - 4].isalnum())):
            start = token.start - 3
    if start is None or not token.morphemes:
        return None
    particle = token.morphemes[0]
    if (token.text in {"이에요", "예요", "입니다"} and particle.tag == "VCP"
            and token.morphemes[-1].tag == "EF"):
        # ‘금’이에요 vs ‘토’예요. The copula attaches outside the
        # closing mark. It identifies the label and is not an extra noun.
        inner = text[start + 1:token.start - 1].strip()
        if token.text != "입니다" and "가" <= inner[-1] <= "힣":
            has_final = bool((ord(inner[-1]) - ord("가")) % 28)
            if has_final != (token.text == "이에요"):
                return None
        return inner
    if (particle.tag not in {"JX", "JKS", "JKO", "JKG", "JC", "JKB"}
            or particle.start or particle.form != token.text[:particle.end]):
        return None
    inner = text[start + 1:token.start - 1].strip()
    last = inner.rstrip(".?!。？！")[-1:]
    if "가" <= last <= "힣":
        final = (ord(last) - ord("가")) % 28
        if particle.form in ({"는", "가", "를", "와"} if final else {"은", "이", "을", "과"}):
            return None
        if particle.form in {"으로", "로"} and (particle.form == "로") != (final in {0, 8}):
            return None
    return inner


def _limit(noun: str, before: AnalysisToken | None, pred: str, after: list[AnalysisToken]) -> str | None:
    """Classify nominal 까지. A limit on scope need not be a time or place."""
    if _temporal(noun, before) or noun == "출발":
        return "Time"
    if before and before.text.endswith(("번째", "째")) and noun in {"쪽", "장", "문제", "단계", "줄"}:
        # Read through the tenth sheet (열 번째 장까지), as distinct
        # from a maximum of ten sheets (열 장까지).
        return "Extent"
    # 역까지 거리가 얼마나 돼요? measures a route even when its
    # predicate is a measurement rather than an explicit motion verb.
    if pred in {"되", "멀", "가깝", "짧", "길", "재", "계산"} and after and any(
        p.form == "거리" and p.tag == "NNG" for p in after[0].morphemes
    ):
        return "Destination"
    if noun in (_AMOUNT | {"켤레", "벌", "상자", "권", "봉지", "쌍"}) - {"층"} or noun.endswith(("미터", "그램", "리터", "명")):
        return "Limit"
    if noun in {"여기", "거기", "어디", "저기", "끝", "중간", "마지막", "절반", "마지막쪽"} and pred in {
        "읽", "쓰", "말", "듣", "알아듣", "설명", "확인", "인쇄", "이야기", "공부", "잘하", "잘", "하", "수행", "따지", "해내",
        "웃기", "맡", "다루", "포함", "견디", "참", "알", "조사", "밝히", "생각", "되", "결정", "끝내", "검토",
    }:
        return "Extent"
    if noun in {"여기", "거기", "어디", "끝"} and (
        not pred or pred in {"같", "다르", "나누", "설정"} or any(w.text.startswith("범위") for w in after[:2])
    ):
        return "Extent"
    if noun == "속" and pred in {"익히", "익", "굽", "데우", "찌", "스미", "젖"}:
        return "Extent"
    if noun in {"모습", "정도", "이름", "범위", "내용", "자세한", "속", "뱃속"} and pred in {"알", "모르", "파악", "기억", "보이"}:
        return "Extent"
    if (noun in {"수수료", "비용", "요금", "식비", "교통비", "잔돈", "경비", "배달료", "배송비", "세금", "이자", "돈"}
            and pred in {"내", "돌려주", "받", "돌려받", "확인", "챙기", "들", "포함", "더하", "포함되", "합치", "계산"}):
        return "Extra"
    if noun in {"글", "문서", "사진", "기록", "문자", "도구", "가구", "기계", "파일", "자료", "책", "물건", "사람들"} and pred in {
        "삭제", "지우", "잃", "없애", "버리", "보내", "바꾸", "교환", "추가", "공개", "반대", "찬성", "몰리", "알",
    }:
        return "Extra"
    if noun in {"아침밥", "아침", "아침식사", "식사", "음료", "간식", "야식", "음식", "후식", "과일", "밥"} and any(
        _pred(w) in {"준비", "시켜", "시키", "먹", "마시", "만들", "사", "포함", "차리"} for w in after
    ):
        return "Extra"
    if pred in {"더해지", "덧붙이", "보태", "더하", "포함"} or noun in {"이유", "나이", "주소"} and pred in {"묻", "물어보", "밝히"}:
        return "Extra"
    if noun in {"앞", "뒤", "창구", "마을", "옆", "시내", "학교", "집", "회사", "역", "가게", "욕실", "정문", "출구", "입구"} and (
        pred in {"따라오", "따라가", "넓히", "이어지", "운행", "확대", "안내", "지나", "지나가"} or not pred
    ):
        return "Destination"
    if pred in _MOVE | {"걸리", "들", "올리", "숙이", "내리", "배웅", "안내", "운행", "돌아가", "이어지",
                        "기어가", "달려오", "쫓아오", "따라오", "들려오", "퍼지"} or any(
        p.form in {"미터", "킬로미터", "시간", "분", "정거장", "원", "얼마"} for w in after[:4] for p in w.morphemes
    ):
        return "Destination"
    return None


def _start(
    host: AnalysisToken, noun: str, before: AnalysisToken | None, after: list[AnalysisToken], pred: str,
) -> str | None:
    """Separate time, lower bounds and order of action before 부터."""
    parts = host.morphemes
    if not any(p.tag == "JX" and p.form == "부터" for p in parts):
        return None
    previous = before.text if before else ""
    if noun in {"일", "말", "반", "분", "중", "전", "달", "해"}:
        # 쉬운 일부터 (work) vs 오 일부터 (May 5, etc.), and
        # 친구 말부터 vs 연말 or 다음 달 말부터.
        if noun == "말":
            if previous.endswith(("년", "달", "월", "학기", "주", "세기", "분기")) and parts[0].tag == "NNB":
                return "Time"
        elif noun == "반":
            if previous.endswith(("시", "시간", "분")):
                return "Time"
        elif noun == "일" and parts[0].tag == "NNG":
            if before and _measurement(before):
                return "Time"
        elif noun in {"분", "달", "해"} and parts[0].tag == "NNG" and not previous:
            return None
        elif _temporal(noun, before):
            return "Time"
    elif _temporal(noun, before) or noun in {
        "언제", "지금", "엊그제", "엊그저께", "늦겨울", "재작년", "오래전", "일찍", "탄생", "출생", "설립", "창립",
    }:
        return "Time"
    for w in after:
        if w.morphology.get("JX") == "까지" or w.morphology.get("InnerParticle") == "까지":
            return "LowerBound"
        if w.morphology.get("EC") or w.morphology.get("EF"):
            break
    if (noun in {"번째", "여기", "저기", "거기", "출발선"}
            or previous.endswith(("번째", "째")) and noun in {"쪽", "장", "문제", "단계", "줄"}
            or noun in {"장", "쪽", "번", "원", "층", "살", "세", "개", "명", "점", "미터"}
            and before and _measurement(before)
            or re.fullmatch(r"\d+(?:번|쪽|원|층|살|세|명|개|점|미터)", noun)):
        return "LowerBound"
    if noun in {"어디", "눈가", "손", "발", "팔", "머리", "무릎", "허리"} and (
        pred in {"빨개지", "아프", "붓", "막히", "다치", "시리", "저리", "가렵"} or host.morphology.get("Copula")
    ):
        return "LowerBound"
    if pred and any(p.tag in {"NNP", "NNG", "NNB", "NP", "NR"} for p in parts):
        return "Priority"
    return None


def particle_role(
    words: list[AnalysisToken], index: int, text: str, by_start: dict[int, AnalysisToken],
) -> str | None:
    host = words[index]
    parts = host.morphemes
    if (inner := quoted_host(text, host)) is not None:
        # A quoted weekday abbreviation still denotes a time. A quoted
        # tab or chapter name can be the context in which to look.
        tail = _STOP.split(text[host.end:host.end + 40], maxsplit=1)[0]
        if host.text == "에" and (inner in set("월화수목금토일") or inner in _TIME):
            return "Time"
        if (parts[0].form == "에서"
                and (text[host.start - 1] == ")" or re.search(r"고르|선택|찾|확인|바꾸|변경|누르|눌러|빠지|빠진", tail))):
            return "Context"
        if parts[0].form == "에" and re.search(r"인용|적힌|나온|쓰인|실린|담긴|나타난", tail):
            return "Position"
        if host.text in {"로", "으로"} and re.search(r"(?:골랐|고르|선정|정했|뽑았)", tail):
            return "Result"
        if host.text in {"로", "으로"} and re.search(r"(?:읽|해석|보았|분류)", tail):
            return "Classification"
        if host.text == "에" and re.match(r"\s+(?:대해|대한|대하여|관한|관해)", tail):
            return "About"
        if parts[0].tag == "JC":
            return "List"
        if host.text in {"과", "와"} and re.search(r"같|다르|비슷|비교|맞지", tail):
            return "Comparison"
    if len(parts) < 2:
        return None
    if (parts[-1].tag == "JX" and parts[-1].form == "부터"
            and parts[-2].tag in {"EC", "EF"} and parts[-2].form in {"는지", "은지", "ᆫ지", "을지", "ᆯ지"}):
        # 언제 갈지부터 정해요. The item to settle first is itself
        # an embedded question. 고부터 is a different construction.
        return "Priority"
    case = next((m for m in parts[1:] if m.tag in {"JKB", "JC", "JX"}), None)
    if not case or case.form not in {
        "에", "에서", "서", "으로", "로", "ᆯ로", "하고", "과", "와", "랑", "이랑", "에게", "한테", "까지", "마다", "부터",
    } or any(p.tag.startswith("E") for p in parts if p.start < case.start):
        return None
    noun = host.text[:case.start]
    if case.form == "에게" and contracted_dative(host):
        noun = parts[0].form
    # In 이걸로 (이것으로) the case and the nominal overlap in 걸.
    if case.form in {"으로", "ᆯ로"} and re.fullmatch(r"[이그저]?걸로(?:는|만|도|요)?", host.text) and any(
        p.form in {"것", "거", "이거", "그거", "저거"} and p.tag in {"NNB", "NP"} for p in parts
    ):
        noun = "것"
    if case.form in {"으로", "ᆯ로"} and host.text == "뭘로" and (parts[0].form, parts[0].tag) == ("뭐", "NP"):
        noun = "뭐"
    if not noun:
        return None
    before = words[index - 1] if index and words[index - 1].end + 1 == host.start else None
    if case.tag == "JKB" and case.form == "에" and noun in {"외", "이외"}:
        # An exception or a further member, never a destination or
        # position. Require the range expressed by the prior nominal.
        if (before and before.morphemes and parts[0].form == noun and parts[0].tag in {"NNB", "NNG"}
                and before.morphemes[-1].tag in {"NNG", "NNP", "NNB", "NP", "NR", "MM", "XSN", "SN", "SL", "ETN"}):
            return "Beyond"
        return None
    if case.form == "마다" and case.tag == "JX":
        # 주말마다 repeats in time. In 층마다 the same property is
        # distributed over a set. The final syllable alone is ambiguous
        # (e.g. 휴일, 과일), and the verb 마다하다 has no such particle.
        if noun == "반":
            return "Interval" if before and before.text.endswith(("시간", "달", "년")) else "Each"
        if _temporal(noun, before) or noun in _UNIT or noun in {
            "계절", "하루", "이틀", "사흘", "나흘", "일주일", "보름", "해질녘", "순간", "매번", "끼니",
        }:
            return "Interval"
        if any(p.tag in {"NNG", "NNP", "NNB", "NP", "NR"} for p in parts[:parts.index(case)]):
            return "Each"
        return None
    after = []
    for w in words[index + 1:index + 10]:
        if _STOP.search(text, host.end, w.start + 1) or w.text in {",", "，"}:
            break
        after.append(w)
    head = by_start.get(host.head_start)
    pred = _pred(head) if head and head in after else ""
    first = next((w for w in after if _pred(w) and w.text not in {"어떻게", "이렇게", "그렇게", "저렇게"}), None)
    # A relative clause can modify an intervening object, e.g. 인터넷으로
    # 안 쓰는 책을 팔다. It does not supply the manner of the main action.
    if first and (not pred or first.morphemes[-1].tag in {"EF", "EC"} and first.start < head.start):
        pred = _pred(first)
    if case.form == "부터":
        return _start(host, noun, before, after, pred)
    if case.form == "에":
        # The book is the object of interest in 책에 흥미를 느끼다.
        # Contrast 책에 그림이 있다, where it is a location.
        if (any(w.text in {"흥미를", "관심을", "초점을", "열정을", "노력을", "정성을"} for w in after[:3])
                and pred in {"느끼", "가지", "갖", "쏟", "보이", "두", "맞추", "기울이"}):
            return "Target"
        if noun == "파일" and pred == "되" and any(
            w.morphology.get("JKB") in {"로", "으로"} for w in after[:3]
        ):
            return "Position"
        if noun in {"소개", "소개서", "설명", "설명서", "기사", "기록", "일기"} and head in after and (
            _pred(head) in {"쓰", "적", "넣", "담", "기록"} and any(
                w.morphology.get("EC") in {"다고", "ㄴ다고", "는다고", "라고", "이라고"} for w in after
                if w.start < head.start
            )
        ):
            return "Destination"
        # A challenge is directed at a claim. A headline can also
        # simply be the place where a date or name is written.
        if (noun in {"제목", "글", "문단", "결과", "내용", "주장", "발언", "사진", "기사", "광고", "설명", "결정", "계획"}
                and any(w.text in {"문제를", "의문을", "이의를", "반론을", "의심을"} for w in after[:4])
                and any(_pred(w) in {"제기", "나타내", "품", "갖", "표", "던지"} for w in after[:5])):
            return "Target"
        if noun in {"대화방", "문단", "제목", "문장", "원고"}:
            if pred in {"쓰", "입력", "올리", "적", "싣", "넣", "추가", "붙이"} or any(
                _pred(w) in {"쓰", "입력", "올리", "넣"} for w in after[:6]
                if w.morphemes[-1].tag in {"EF", "EC", "ETM", "ETN"}
            ):
                return "Destination"
        if noun in {"학교", "회사", "가족", "동아리", "마을", "모임"} and after and after[0].text in {"난리가", "일이"}:
            if pred in {"나", "생기", "벌어지"}:
                return "Position"
        # 한 번에 맞히다 counts attempts to reach one outcome. The
        # quantity per occasion in 한 번에 두 명씩 instead gives a rate.
        if (noun == "번" and before and before.text in {"한", "두", "세", "네", "몇"}
                and pred in {"알아맞히", "맞히", "맞추", "통과", "성공", "외우", "모시", "합격", "풀"}
                and not any(w.text.endswith("씩") or w.morphology.get("Classifier") for w in after[:3])):
            return "WithinCount"
        if pred == "부딪치" and noun in {"차", "자동차", "벽", "책상", "문", "나무", "모서리", "기둥", "창문", "돌"}:
            return "Target"
        if pred in {"요구", "요청", "건의", "문의"} and noun in {"방송사", "신문사", "기관", "학교", "회사", "정부", "시청", "본사"}:
            return "Target"
        if noun in {"건의문", "요청", "문의", "질문", "글", "편지"} and any(w.text.startswith(("답변", "답장", "답이")) for w in after[:2]):
            return "Target"
        if (noun in {"기사", "안내문", "공지", "신문", "책", "글", "사진", "화면", "문서", "영상", "포스터"}
                and (pred in {"적히", "찍히", "실리", "나오", "인용", "나타나", "담기", "쓰이", "강조"}
                     or pred in {"있", "없"} and any(w.text in {"부분이", "내용이", "말이", "답이"} for w in after))):
            return "Position"
        if noun == "사이" and before and (
            before.morphology.get("ETM") in {"는", "은", "ㄴ", "던"}
            and before.morphology.get("Predicate") in {"VV", "VX", "XSV"}
            or before.text in {"하룻밤", "하루", "한순간", "며칠", "잠깐", "일주일", "한동안", "이틀", "어느새"}
            or any(w.text in {"시간이", "시간은", "시간도", "세월이"} or (
                w.morphemes and w.morphemes[0].tag == "NNB"
                and w.morphemes[0].form in {"시간", "년", "분", "초", "달", "개월", "해"}
            ) for w in after[:3]) and any(_pred(w) in {"지나", "흐르"} for w in after[:4])
        ):
            # In a temporal gap an event can take place. 학교와 공원
            # 사이에 instead places one thing between two others.
            return "Time"
        if pred == "걸리" and noun in {"감기", "병", "독감", "질병", "유행병", "폐렴", "암"}:
            return "Condition"
        if pred == "풀" and any(w.text in {"짐을", "짐도", "짐부터"} for w in after[:3]):
            return "Destination"
        if (noun in {"장식", "보관", "청소", "포장", "연습", "요리", "수리"}
                and any(_pred(w) in {"쓰", "사용", "이용"} for w in after)):
            return "Target"
        if noun in {"질문", "문항"} and re.search(r"응답|대답|답했|답하|답한", text[host.end:host.end + 35]):
            return "Target"
        # In 다 먹은 뒤에 접시를 놓다 the preceding action makes 뒤
        # temporal even when the next verb can take a destination.
        if noun == "뒤" and before and before.text != "그" and _temporal(noun, before):
            return "Time"
        sentence = _STOP.split(text[host.end:host.end + 120], maxsplit=1)[0]
        if first and first.text.endswith("기로") and first.morphology.get("ETN") == "기":
            # In 역에 가기로 하다 the destination belongs to 가다.
            pred = _pred(first)
        if noun in {"질문", "문항", "설문", "의견", "요청"} and pred in {"응답", "답변", "대답", "답", "반대", "찬성"}:
            return "Target"
        if noun in {"가격", "요금", "비용", "값", "금액", "예산"} and re.search(r"포함(?:되|됩|돼|됐)|들어 있", sentence):
            return "Position"
        if noun in {"이름", "연락처", "주소", "항목", "번호", "국적", "빈칸"} and re.match(
            r"\s+[^,]+,.+?에(?:는)?\s+.+?(?:쓰세|적으세|기입하)", sentence
        ):
            return "Destination"
        if noun in {"파일", "기록", "문서", "계획표", "일정표", "안내문", "안내판", "옆", "위", "아래", "이메일"} and (
            "," in sentence and re.search(r"적혀|쓰여|있(?:습|어)|표시|나타나", sentence)
            or re.search(r"^(?:\s+[가-힣]+){1,3}(?:이라고|라고) (?:적으|쓰|써)", sentence)
        ):
            return "Position" if re.search(r"적혀|쓰여|있(?:습|어)|표시|나타나", sentence) else "Destination"
        if noun in {"사진", "그림", "영상", "화면"} and any(_pred(w) in {"찍히", "보이", "나오"} for w in after[:3]):
            return "Position"
        if (noun in {"뒤", "앞", "장면", "부분", "페이지", "쪽"} and any(
            _pred(w) in {"소개", "등장", "실리", "쓰이", "나오", "인쇄", "적히", "드러나"} for w in after[:10]
        )):
            return "Position"
        if noun in {"난방", "교통", "식사", "공부", "여행", "생활", "교육", "사업", "업무"} and re.match(
            r"\s+드는\s+(?:돈|시간|비용|노력)", sentence
        ):
            return "Target"
        if noun in {"그릇", "컵", "접시"} and any(_pred(w) in {"담", "덜", "붓"} for w in after[:4]):
            return "Destination"
        if noun in {"그림", "사진", "무대", "공간", "방", "교실", "옷"} and re.search(r"(?:색|무늬)로 (?:하|할|해)", sentence):
            return "Position"
        # In 바지에 작은 구멍이 났다 an automatic parse can attach
        # 바지에 to 작은. An attributive adjective describing the
        # following subject is not the event that locates the hole.
        # Keep verbal relatives such as 집에 가는 날 intact.
        if (len(after) >= 3 and first is after[0] and pred == _pred(first)
                and first.morphology.get("Predicate") == "VA" and first.morphology.get("ETM")
                and after[1].morphology.get("JKS") and _pred(after[2]) in {"나", "맺히", "고이", "생기", "새"}):
            pred = _pred(after[2])
        if first and first.morphology.get("ETM") and (
            noun in {"바늘", "가시", "파편", "칼", "못"} and _pred(first) in {"찔리", "베이"}
            or noun in _RECORD and _pred(first) in {"쓰", "그리", "적", "찍히", "실리", "적히"}
            or noun in _INSTITUTION and _pred(first) in {"신청", "맡기", "보내", "주문"}
            or noun in {"수업", "회의", "여행"} and _pred(first) in {"쓰", "들"}
        ):
            pred = _pred(first)
        if after and after[0].morphology.get("ETM") and _pred(after[0]) in {"같", "다르", "작", "크", "넓", "많", "밝"}:
            for verb in after[1:5]:
                if _pred(verb):
                    if _pred(verb) in {"전하", "알리", "만들", "맞", "찍히", "있", "없", "입", "보이"}:
                        pred = _pred(verb)
                    break
        if noun in {"수업", "동아리", "강의", "모임"} and after and after[0].text in {"자리가", "빈자리가"}:
            if any(_pred(w) in {"나", "있", "없", "생기"} for w in after[:3]):
                return "Position"
        if noun in {"사진", "기사", "문자", "표", "기록", "문서", "이메일", "파일", "안내문", "안내판", "소설", "속담", "기억",
                    "기행문", "소설책", "일기", "수필", "시집", "동화", "교과서", "원고"}:
            # Descriptions inside a record can have their own verb and
            # arguments. In 사진에는 바다가 보여요, the frame is spatial.
            if (parts[-1].form == "는" and pred not in {"쓰", "기록", "넣", "붙이", "추가", "싣", "적", "입력", "반영", "남기"}
                    and not any(w.text.startswith(("관심", "항의", "반대", "동의", "찬성")) for w in after[:2])
                    and (any(w.morphology.get("JKS") or w.morphology.get("Copula") for w in after)
                         or re.search(r"(?:다고|라고|냐고|자고) (?:했습니다|했어|했습|했대|했지|한다)", sentence)
                         or after and after[0].text in {"‘", "“"})):
                return "Position"
        if noun in {"기록", "사진", "문서", "계획", "설명", "예고", "표", "파일", "기사", "메일", "이메일"} and any(
            w.text.startswith(("적혀", "실려", "쓰여", "나와", "표시돼")) for w in after
        ):
            return "Position"
        # A quoted message can include its own punctuation. Check for
        # the reporting verb outside the balanced quotation.
        if noun in _RECORD | {"옆", "아래", "위", "뒤"}:
            rest = text[host.end:host.end + 130]
            if re.match(r'\s*[“‘][^”’\n]*[”’](?:이?라고|하고)\s+(?:적|쓰|써|썼|기록)', rest):
                return "Position" if re.match(r'\s*[“‘][^”’\n]*[”’].{0,5}(?:적혀|쓰여)', rest) else "Destination"
            if re.match(r"\s*‘[^’\n]+’,[^.?!\n]*(?:적혀|쓰여)", rest):
                return "Position"
        if noun in _INSTITUTION | {"수업", "회사", "학과", "팀", "반", "식당", "방", "큰길", "강가", "무대", "옆", "앞", "옆방", "어디"} and (
            first and _pred(first) in {"가", "서", "오", "들어가"} and first.morphemes[-1].tag in {"EC", "ETN"}
            and pred in {"하", "시작", "좋", "싫", "어렵", "편하", "필요"}
        ):
            pred = _pred(first)
        if (any(w.morphology.get("Classifier") and w.morphology.get("Copula") for w in after)
                and any(w.morphology.get("JKS") for w in after[:3]) and not _temporal(noun, before)):
            # 방에는 침대가 두 개예요. The count predicates the
            # number present in the room, without a separate 있다.
            return "Position"
        if noun in {"눈", "볼", "얼굴"} and any(w.text.startswith(("눈물", "땀", "물방울")) for w in after[:2]):
            return "Position"
        if noun == "구멍" and any(_pred(w) in {"끼", "끼우", "넣", "꽂"} for w in after):
            return "Destination"
        if (noun in {"시장", "공원", "역", "집", "교실", "방", "가게", "도시", "지방", "세상", "동네", "옆방", "학교", "시", "관광지", "곳"}
                and not _temporal(noun, before) and any(_pred(w) in {"많", "적", "있", "없"} for w in after)
                and first and (first.morphemes[-1].tag not in {"EC", "EF"}
                               or parts[-1].tag == "JX" and any(w.morphology.get("ETM") for w in after))):
            return "Position"
        if noun == "중" and before and (
            before.text in {"것", "명", "분", "개", "곳", "대", "끼", "둘", "셋", "사진", "가방", "분실물", "내용", "대상자", "해물"}
            or before.text.endswith(("들", "학과"))
            or before.text not in _TIME | {"여행", "공사", "준비", "회의", "공부", "수업", "운전", "산책", "수리", "운반", "통화"} and any(
                w.text.startswith(("어느", "어떤", "어디", "누가", "누구", "가장", "제일", "몇")) for w in after[:3]
            )
        ):
            return "Selection"
        return _e(noun, pred, before, after)
    if case.form in {"로", "으로", "ᆯ로"}:
        if noun == "중심" and before and before.morphology.get("JKO") and pred in {
            "준비", "살피", "구성", "다루", "진행", "이루어지", "모이", "전개", "발달", "쓰", "설명",
        }:
            return "Capacity"
        if noun in {"이야기", "비유", "경고", "표현", "상징", "주장"} and pred in {"보", "해석", "받아들이"}:
            return "Classification"
        # In 과일로는 사과와 배가 있어요 the topic provides the
        # category and the subject gives examples. Compare 지하철로는
        # 갈 수 있어요 and 앞으로는 산이 있어요 (means, direction).
        if (case.tag == "JKB" and parts[-1].form == "는" and parts[-1].tag == "JX"
                and pred == "있" and any(w.morphology.get("JKS") for w in after[:6])
                and noun in {
                    "예", "사례", "종류", "대표", "방법", "후식", "음료", "반찬", "간식", "음식", "재료", "과일",
                    "물건", "상품", "제품", "가전제품", "가구", "기구", "도구", "악기", "운동", "행사", "공연",
                    "시설", "집", "주택", "방", "가게", "곳", "식당", "장소", "수단", "교통수단", "비용", "공과금",
                }):
            return "Examples"
        if len(parts) >= 3 and parts[0].tag == "SN" and parts[1].tag in {"NNB", "NNG"} and parts[2] == case:
            # 3시로 and 세 시로 have the same temporal unit.
            noun = parts[1].form
        if after and after[0].text in {"변경", "조정", "교체", "연기", "축소", "수정", "선정", "확정", "확대"}:
            return "Result"
        if noun in {"층", "강당", "방", "자리", "입구", "출구", "사무실", "회의실", "안", "안쪽", "바깥", "밖", "곳"} and (
            pred in {"안내", "초대", "초청", "인도", "모시", "이끌", "데리"} or not pred and parts[-1].form == "요"
        ):
            return "Direction"
        if noun in {"길", "계단", "입구", "골목", "도로", "차로", "출구"} and after and after[0].text in {"진입", "직진", "이동", "출발"}:
            return "Direction"
        if not pred and (noun in _CONTACT and parts[-1].form == "만" or noun == "말" and after and after[0].text in {'"', '“', '‘'}):
            return "Medium"
        if noun in {"것", "거"} and parts[-1].form == "요" and before and before.morphology.get("ETM"):
            return "Result"
        if noun in {"거짓", "사실", "진실", "뜻", "의미", "농담", "오해", "문제", "실수", "허위", "예고", "것", "인물", "사람"} and pred in {
            "밝혀지", "읽히", "해석", "받아들이", "들리", "드러나", "판명",
        }:
            return "Classification"
        if noun in {"치수", "색", "색깔", "크기", "제목", "사이즈"} and pred in {
            "주", "고르", "주문", "싣", "결정", "하", "정하",
        }:
            return "Result"
        if noun == "예" and head and _pred(head) in {"들", "꼽", "제시"} and not _STOP.search(text, host.end, head.start):
            # Quoted examples can themselves be conjugated predicates.
            return "Capacity"
        if noun in {"사람들", "아이들", "관객들", "손님들", "사람", "관객", "승객", "차량", "먼지", "연기", "물건"} and pred in {
            "가득", "차", "차오르", "붐비", "넘치", "메워지",
        }:
            return "Material"
        if noun in {"명", "번", "회", "개", "장", "표", "건", "점"} and pred in {"세", "계산", "치", "간주"}:
            return "Classification"
        if noun in {"개", "번", "장", "명", "시", "분", "일", "날", "시간", "주", "달", "세트"} and pred in {
            "적히", "쓰이", "표시", "기재", "조절", "주문", "신청", "하", "정하", "당기", "측정",
        }:
            return "Result"
        if noun in {"방송", "보도", "문자", "인터넷", "신문"} and pred in {"줄이", "전하", "바로잡", "해명", "정정"}:
            return "Medium"
        if noun in {"보도", "기사", "소문", "발언"} and pred in {"생기", "발생", "커지", "늘어나", "입"}:
            return "Cause"
        if noun in {"수단", "비용", "경비", "자금", "용돈", "생활비", "여비", "보증금", "비상금", "예산"} and pred in {
            "가지", "챙기", "들", "마련", "두", "꺼내", "준비", "가져가", "배정",
        }:
            return "Capacity"
        if noun in {"외투", "선물", "후식", "아침", "점심", "저녁", "식사", "간식", "안주", "교재", "대표"} and any(
            _pred(w) in {"고르", "선택", "사", "쓰", "마련", "내놓", "정하", "뽑", "내밀"} for w in after
        ):
            return "Capacity"
        if (noun in {"음식", "밥", "라면", "빵", "죽", "과일", "도시락", "물", "차", "음료"} and pred in {
            "때우", "먹", "마시", "대접", "대신", "해결", "하", "채우",
        }) or noun in {"것", "거", "인사", "노래", "이야기", "공연", "소개", "행사", "질문", "말"} and pred in {
            "시작", "끝내", "마치",
        }:
            return "Manner"
        if (noun in {"주차권", "승차권", "회원증", "카드", "상품권", "입장권"} and after
                and any(w.text.startswith(("무료", "할인", "입장", "주차", "계산", "지불", "구입")) for w in after)):
            return "Instrument"
        if noun == "대" and before and _measurement(before) and pred in {"하", "연주", "촬영", "찍", "찍으", "운반"}:
            return "Instrument"
        if noun in {"부탁", "요청", "점검", "변경", "착오", "취소", "사정", "고장", "일정", "사고"} and any(
            _pred(w) in {"문의", "문의드리", "전화", "연락", "연락드리", "알리", "전하", "드리"} for w in after
        ):
            return "Cause"
        # 하늘은 보라색으로, 꽃은 흰색으로 칠했어요 shares one
        # predicate across two topic phrases. A comma still ends an
        # ordinary clause. Require a parallel case and explicit head
        # for both phrases before borrowing the predicate.
        if (not after and head and before and before.morphology.get("JX") in {"은", "는"}
                and text[host.end:host.end + 1] in {",", "，"} and head.start > host.end
                and not _STOP.search(text, host.end, head.start)):
            parallel = [w for w in words[index + 1:index + 6] if host.end < w.start < head.start]
            if (len(parallel) == 2 and parallel[0].morphology.get("JX") in {"은", "는"}
                    and parallel[1].morphology.get("JKB") in {"로", "으로"}
                    and parallel[1].head_start == head.start and _pred(head)):
                pred = _pred(head)
        if any(p.tag == "XSN" and p.form in {"별", "적"} and p.end == case.start for p in parts):
            # 생산적으로 and 학년별로 describe how something is
            # done. A lexical 별 (star) or 목적 (purpose) is different.
            return "Manner"
        if noun in _MEDIA and parts[-1].form == "요" and not pred:
            return "Medium"
        if noun.endswith(("어", "말")) and noun in _MEDIA and pred in {"되", "적히", "쓰이"}:
            return "Medium"
        if noun in {"물", "물감", "기름", "천"} and pred in {"빨", "깨끗이", "씻", "닦", "그리", "묻히"}:
            return "Instrument"
        if first and _pred(first) in {"갈아입", "갈아신"} and noun.endswith(("옷", "복", "화", "바지", "신발", "구두")):
            # In 수영복으로 갈아입는 곳 the new outfit belongs to
            # 갈아입다 even under a main clause describing a place.
            return "Result"
        if noun in {"오늘", "내일", "어제", "모레", "금일", "올해", "이번"} and any(_pred(w) == "되" for w in after) and any(
            w.morphemes and w.morphemes[0].form in _UNIT | {"일주일", "하루", "이틀", "사흘", "나흘", "열흘", "보름"}
            for w in after
        ):
            return "Through"
        if pred == "놀" and any(_pred(w) in {"오", "가"} for w in after):
            return "Direction"
        if pred in {"표시", "기록", "나오", "적히"} and noun in {"날짜", "시간", "시각", "금액", "가격"}:
            return "Result"
        return _ro(noun, pred, after)
    if case.form in {"에서", "서"}:
        if pred == "들려오":
            return "Origin"
        if noun in {"매체", "언론", "누리집"} and pred in {"인용", "전하", "보도", "발표", "다루", "소개", "전해지"}:
            return "Context"
        if noun in {"가운데", "중간"} and pred in {"멈추", "서", "쉬", "만나", "기다리"} and (
            before and before.text in {"길", "다리", "도로", "무대", "공원", "마당", "방", "마을", "거리"}
        ):
            return "Activity"
        if noun in {"무대", "강당", "극장", "공연장"} and pred in {"외치", "연기", "부르", "공연", "연주", "춤추"}:
            return "Activity"
        if noun in {"마을", "곳", "지점", "지역", "시내", "센터"} and (
            pred in {"운영", "실시", "진행", "다루", "나타나", "시행", "하", "열리"}
            or head in after and head.text in {"운영", "실시", "진행", "시행"}
        ):
            return "Activity"
        if (noun in {"정문", "입구", "출구", "문", "역", "여기"} and after
                and after[0].text in {"왼쪽", "오른쪽", "건너편", "맞은편", "왼편", "오른편"}):
            return "Origin"
        if (any(w.morphology.get("JKB") in {"으로", "로"} for w in after[:4])
                and (pred in _RESULT or head in after and head.text in {"변경", "수정", "조정"})
                and any(p.tag in {"NR", "SN"} for p in parts[:-1]) and parts[-2].form in _AMOUNT | _UNIT):
            return "InitialValue"
        # The recruiter can be separated from 모집하다 by a fairly
        # long description of the people being sought. A verb inside
        # that description cannot identify the recruiter's role.
        if (noun in {"도서관", "시", "구", "시청", "교육원", "대학", "학교", "회사", "기관", "협회"}
                and any(_pred(w) in {"모집", "선발", "채용"} for w in after)
                and not any(w.morphology.get("JKS") for w in after)):
            return "Collective"
        if noun in {"교무실", "사무실", "사무소", "기관", "학교"} and pred == "보내" and any(
            w.text.startswith(("문자", "이메일", "메일", "편지", "공문")) for w in after
        ):
            return "Origin"
        if pred == "내리":
            # 역에서 내리다 names the stop. 버스에서 내리다
            # names the vehicle one leaves at that stop.
            return "Origin" if noun in _TRANSIT else "Activity"
        if pred == "나오" and noun in {"식당", "음식점", "카페", "빵집", "호텔"} and any(
            w.morphemes and w.morphemes[0].form in {"식사", "국", "밥", "반찬", "빵", "음료", "음식", "요리", "커피"}
            and w.morphemes[-1].tag in {"JKS", "JX"} for w in after[:3]
        ):
            return "Activity"
        if pred in {"들어오", "새어나오", "흘러나오", "빠져나오"} and noun in {
            "창문", "문", "현관", "입구", "출구", "방", "옆방", "구멍", "틈", "밖", "안",
        }:
            return "Origin"
        if noun in {"시", "군", "구", "시청", "구청", "위원회", "교육부", "정부", "국회", "교육원", "대학", "학교",
                    "회사", "본사", "경찰", "기상청", "기관", "도서관", "은행", "연구소",
                    "출판사", "신문사", "방송사", "문화원", "협회", "교육청"} and pred in {
            "발표", "세우", "설립", "폐지", "지원", "알리", "결정", "폐쇄", "검토", "신설", "운영", "보내오",
            "제공", "통보", "허가", "들어주", "거절", "요청", "승인", "발급", "주최", "모집", "인정", "취소", "지정", "지급",
            "공개", "취재", "펴내", "보도", "선발", "채용", "전하",
        } and not any(
            # In 시에서 결정한다는 소문이 있다, 소문이 belongs
            # to the main clause. In 시에서 주민이 결정한다,
            # 주민이 is the actor and 시에서 gives the location.
            w.morphology.get("CaseMark") == "JKS"
            for w in after if first is None or w.start < first.start
        ):
            return "Collective"
        if noun in {"학교", "회사", "나라", "시", "교육원", "구청", "시청", "위원회", "기관", "안내소"} and pred in {
            "받", "듣", "보내오", "전해지", "오", "날아오",
        }:
            return "Origin"
        if noun in {"자료", "표", "그림", "도표", "근무표", "통계", "내용", "인터뷰", "장면", "조사", "기사", "노래",
                    "책", "설문", "영상", "신문", "글", "글귀", "화면", "사진", "대화", "방송", "이야기",
                    "영화", "요리법", "그래프", "보고서", "문서", "결과", "지도", "설문지", "방송국", "비디오"} and pred not in _MOVE:
            return "Context"
        if (pred == "나" and any(
            w.morphemes and w.morphemes[0].form in {"소리", "냄새", "향기", "김", "연기"}
            and w.morphemes[-1].tag in {"JKS", "JX"} for w in after[:4]
        ) and noun in {
            "꽃", "과일", "감자", "냄비", "국", "음식", "빵", "옷", "입", "기계", "전화기", "라디오", "스피커", "컴퓨터",
        }):
            # A physical source (꽃에서 향기가 나요) contrasts with
            # the place in which someone perceives or makes a sound.
            return "Origin"
        if noun in {"대회", "경기", "시합", "경주"} and pred in {"달리", "뛰", "이기", "지", "참가"}:
            return "Activity"
        if pred == "보내" and any(w.morphemes and w.morphemes[0].form in {"시간", "분", "일", "주일", "달"}
                                 and w.morphemes[-1].tag == "JKO" for w in after):
            return "Activity"
        if pred in _RESULT and any(w.morphemes and w.morphemes[-1].tag == "JKB"
                                   and w.morphemes[-1].form in {"로", "으로"} for w in after[:4]):
            # The original value of a change, e.g. 두 시에서 세 시로.
            if _temporal(noun, before) or noun in _AMOUNT:
                return "InitialValue"
        if pred == "일어나" and noun in {"침대", "의자", "자리", "소파", "바닥"}:
            return "Origin"
        if pred == "오" and any(w.text in {"전화가", "전화도", "연락이", "소식이", "편지가"} for w in after[:3]):
            return "Origin"
        if noun in {"중", "가운데"}:
            return "Selection"
        if pred in {"멀", "가깝"} or pred == "떨어지" and _separation(after):
            return "Distance"
        # A physical fall has an origin. 시험에서 떨어지다, for
        # instance, describes failure and has no point of departure.
        if pred == "떨어지" and noun in _SURFACE | {"천장", "옥상", "지붕", "절벽", "계단", "산", "위층", "높은 곳"}:
            return "Origin"
        if pred in {"나가", "떠나", "출발", "돌아오", "걸어오", "흘러나오", "나오", "뛰어나오"} or any(
            w.text.endswith(("까지", "까지는", "까지도", "까지만")) for w in after[:4]
        ):
            return "Origin"
        if pred in {"걷", "걸어가", "걸리"} and any(
            any(p.form in {"미터", "킬로미터", "분"} for p in w.morphemes) for w in after[:5]
        ):
            return "Origin"
        if case.form == "서":
            if pred in {"오", "나오", "걸리"}:
                return "Origin"
            if pred:
                return "Activity"
        if pred in {"일", "일하", "공부", "기다리", "구입", "운동", "세탁", "준비", "걷", "달리", "앉", "뛰", "헤어지",
                    "좌회전", "우회전", "회전", "모이", "먹", "마시", "기념", "듣", "찾", "확인", "확인하", "쉬", "열리",
                    "빨", "붙이", "사용", "출석", "만나", "찍", "추", "묻", "돌보", "머무르", "지내", "묵", "낮추", "구경"}:
            return "Activity"
        if noun in _INSTITUTION | {"복사기", "노트북", "사무소", "연주회", "강연회", "공공장소", "전문점", "쇼핑몰",
                                   "강의실", "마당", "경기장", "소극장", "주방", "옥상", "동호회", "모임", "지역", "축제", "행사",
                                   "아파트", "동네", "주차장", "거실", "강가", "절", "성당", "맞은편", "체험실", "지방"} and pred in {
            "하", "사용", "보다", "보이", "보", "다루", "치", "연습", "인정", "인사", "요리", "이루어지", "실시", "주문",
            "살", "많", "부르", "집중", "물어보", "부탁", "사", "구매", "시작", "발생", "보내", "체험", "자", "없", "있",
        }:
            return "Activity"
        if (noun in {"문", "앞", "뒤", "코너", "사무소", "자리", "사무실", "입구", "안", "밖", "본관", "정문", "오른쪽"}
                and after and after[0].morphemes
                and after[0].morphemes[0].form in {"인사", "좌회전", "우회전", "직진", "근무", "안내", "접수", "대기"}):
            return "Activity"
        if noun in {"앞", "뒤", "끝", "위", "밑", "코너", "문", "출구"} and after and (
            pred in {"보", "보이", "기다리", "나타나", "나", "멈추", "지르", "마주치", "보여주"}
            or any(w.text.startswith(("번째", "차례")) for w in after[:2])
        ):
            return "Activity"
        if noun in {"점", "입장", "측면", "동작", "해설", "설명", "감상문", "재방송", "뉴스", "누리집",
                    "영화", "드라마", "코미디", "소설", "연극", "동화", "작품", "방송극"}:
            return "Context"
        if (noun in {"배", "열차", "기차", "버스"} and pred == "보내" and len(after) > 1
                and after[1].text.startswith(("시절", "한때", "시간", "하루"))):
            return "Activity"
        if parts[-1].tag == "JX" and noun in {
            "안", "밖", "길", "집", "택시", "전철", "버스", "학교", "학원", "체육관", "회사", "가게", "교실",
            "그곳", "한국", "방송", "그림", "책", "여기", "거기", "식당", "병원", "공원", "시장", "문",
            "강의실", "복사기", "사무소", "앞", "뒤", "지역", "옆방", "기관", "소극장", "도서관", "마을", "항구",
            "이곳", "저곳", "장소", "곳", "계단", "자리", "위쪽", "이쪽", "쪽", "사무실", "정문", "정류장",
            "속", "교외", "도심", "가정", "전문점", "매장", "성당", "교회", "절", "동창회", "대회", "경기", "공연", "쇼",
        } and pred not in {"오", "나오", "출발", "보내", "받", "시작"}:
            return "Activity"
    if case.form in {"에게", "한테"}:
        # 에게로 explicitly marks direction. Kiwi can split the two
        # particles, but the first one has no independent role here.
        if any(m.tag == "JKB" and m.form == "로" and m.start == case.end for m in parts[2:]):
            return None
        if after and after[0].text == "소리를" and pred in {"지르", "치"}:
            return "Target"
        if any(w.morphology.get("EC") in {"다고", "ㄴ다고", "는다고", "라고"} and _pred(v) in {"덧붙이", "설명", "전하", "말", "답"}
               for w, v in zip(after, after[1:])):
            return "Recipient"
        if (parts[-1].form == "는" and pred in {"읽히", "들리", "해석", "느껴지", "보이"}
                and any(w.text.endswith(("로", "처럼", "같이")) for w in after[:3])):
            return "Experiencer"
        if any(quote.morphology.get("Copula") and quote.morphology.get("EC") in {"라고", "이라고"}
               and _pred(speech) in {"하", "전하", "말하", "알리", "대답"}
               for quote, speech in zip(after, after[1:])):
            return "Recipient"
        # In 학생에게 책을 읽게 하다, 학생 reads. In 학생에게
        # 책을 주게 하다 the student might instead be the recipient.
        # An embedded transfer verb is insufficient to infer a causee.
        # 읽히다 can be passive (학생들에게 잘 읽히는 글) or
        # causative (학생들에게 글을 읽혔다). Require evidence for an
        # object, including contracted 뭘 and measured 한 줄씩.
        for j, action in enumerate(after):
            if _pred(action) != "읽히":
                continue
            between = after[:j]
            if any(w.morphology.get("JKS") or (
                _pred(w) and w.morphology.get("EC") and not (
                    p and between[p - 1].text == "소리" and _pred(w) == "내"
                )
            ) for p, w in enumerate(between)):
                break
            if any(w.morphology.get("JKO") or w.text == "뭘" or w.text in {
                "줄씩", "문단씩", "문장씩", "쪽씩", "페이지씩", "장씩", "권씩",
            } for w in between):
                return "Causee"
            break
        for action, auxiliary in zip(after, after[1:]):
            if (_pred(action) in {"고르", "선택", "읽", "듣", "연습", "발표", "풀", "먹", "앉", "서"}
                    or _pred(action) == "쓰" and any(w.text in {"이름을", "답을", "답안을"} for w in after)
                    or _pred(action) == "말" and any(w.text == "여부를" for w in after)):
                if (action.morphology.get("EC") == "게" and _pred(auxiliary) == "하"
                        and action.end + 1 == auxiliary.start
                        and not any(w.morphology.get("JKS") for w in after if w.start < action.start)):
                    return "Causee"
        if (pred in {"가", "오", "다가가", "다가오", "달려가", "달려오", "뛰어가", "뛰어오", "걸어가", "걸어오"}
                and not any(w.morphology.get("EC") in {"라고", "으라고", "자고"} for w in after)
                and not any(w.text in {"소식이", "편지가", "전화가", "연락이", "기회가", "답이", "문자가"}
                            for w in words[max(0, index - 3):index + 4])):
            return "PersonalGoal"
        if pred in {"놓", "두", "옮기"} and any(w.text == "가까이" for w in after[:4]):
            return "PersonalGoal"
        if (pred in {"팔", "판매", "확인", "신청", "말씀"} or head in after and head.text in {"보고", "신청", "제출"}
                or pred == "하" and any(w.text in {"뽀뽀를", "키스를"} for w in after[:2])):
            return "Recipient"
        if (head and _pred(head) in {"묻", "물어보", "하", "여쭙", "말하"} and head in after
                and any(w.morphology.get("EC") in {"는지", "은지", "ㄴ지", "라고", "이라고"}
                        for w in after if w.start < head.start)):
            return "Recipient"
        if pred == "적용" or (
            pred == "아니" and parts[-1].form == "나" and after and after[0].text.endswith(("은", "는"))
        ):
            return "Experiencer"
        if not pred and any(w.text in {",", "，"} for w in words[index + 1:index + 5]):
            # A shared predicate can give two recipients different
            # objects, as in 언니에게는 책을, 동생에게는 공을 줬다.
            if re.match(r"[^.?!,]+,\s+\S+(?:에게|한테)는?\s+[^.?!,]*\s(?:물어|묻|주|줬|보내|보냈|드리)", text[host.end:]):
                return "Recipient"
        # With a passive predicate, the marked participant performed
        # the action. Contrast an actual transfer (친구에게 받았다).
        if pred in {"물리", "밀리", "잡히", "쫓기", "밟히", "빼앗기", "뺏기", "들키", "끌려가", "쫓겨나"}:
            return "Agent"
        if (any(w.text in {"도움이", "부담이", "힘이", "위로가", "문제가", "기회가"} for w in after[:3])
                and any(_pred(w) == "되" for w in after[:5])):
            return "Experiencer"
        if pred in {"있", "없"} and any(
            w.morphemes and w.morphemes[-1].tag == "JKS" for w in after[:3]
        ):
            return "Experiencer"
        # In 친구에게 받은 책을 읽으라고 했다 the friend is the source
        # in the relative clause. A later quotation belongs to 했다.
        if (first and first.morphology.get("ETM") and _pred(first) in {"받", "빌리", "배우", "듣", "얻"}):
            return "Source"
        if any(
            a.morphology.get("EC") in {"라고", "으라고", "자고"}
            and a.morphology.get("Predicate") in {"VV", "VX", "XSV"}
            and _pred(b) in {"말", "말하", "전하", "하", "부탁", "요청", "권하", "제안", "알리"}
            for a, b in zip(after, after[1:])
        ):
            return "Recipient"
        if pred in {
            "주", "드리", "전하", "보내", "말하", "쓰", "알리", "건네", "건네주", "보여주", "전화", "연락", "여쭈", "여쭙",
            "여쭤보", "말씀드리", "인사드리", "얘기", "이야기", "설명", "말", "맡기", "양보", "전송", "알려주", "만들어주",
            "주문", "대답", "반납", "배달", "나누어주", "지급", "다가오", "달려가", "달려오", "답", "알려드리",
            "나누", "나눠주", "안내", "공개", "권", "권유", "부탁", "요청", "질문", "다가가", "넘기", "덧붙이",
        }:
            return "Recipient"
        if any(w.text.startswith(("손자", "손녀", "조카", "동생", "삼촌")) and w.morphology.get("Copula") for w in after[:2]):
            return "Experiencer"
        if (after and _pred(after[0]) in {"화나", "화내", "실망", "친절", "미안하"}
                and after[0].morphemes[-1].tag == "ETM"):
            # In 민수 씨한테 화낸 게 아니에요, the feeling belongs
            # to the embedded clause, even under a negated main verb.
            return "Target"
        # The donor belongs to the relative clause in 친구에게 빌린 돈.
        # 갚다 further on can also take an indirect object. Do not use
        # that more distant governor to turn the lender into a recipient.
        if (after and _pred(after[0]) == "빌리" and after[0].morphemes[-1].tag == "ETM"
                and pred in {"갚", "빌리"}):
            return "Source"
        if pred in {"묻", "물어보", "들려주", "보여주", "알려주", "추천", "소개"} or (
            pred in {"치", "하"} and any(
                w.morphemes and w.morphemes[0].form in {"세배", "박수", "자기소개", "부탁", "질문", "인사", "안내", "신청"}
                for w in after[:3]
            )
        ):
            return "Recipient"
        if pred in {
            "맞", "적당", "필요", "중요", "어울리", "쉽", "어렵", "알맞", "좋", "나쁘", "크", "작", "편하", "힘들",
            "낯설", "유리", "불리", "가능", "익숙", "알맞", "적합", "남", "생기", "부족", "유용", "불편", "맞추", "들리",
        }:
            return "Experiencer"
        if pred in {"부치", "내", "던지", "차", "전달", "갚", "뛰", "다가가", "가", "오", "지급", "권하", "묻", "제출", "제공"}:
            return "Recipient"
        if pred in {"화나", "화내", "친절", "친절하", "관심", "미안", "미안하", "감사", "고맙", "실망", "기대"}:
            return "Target"
        if pred in {"받", "빌리", "배우", "듣", "얻", "전해듣", "전해받", "건네받"}:
            return "Source"
    if case.form in {"하고", "이랑", "랑", "과", "와"}:
        if case.form in {"과", "와"} and after:
            # 평소와 같이 describes how something is done, unlike
            # 친구와 같이, where another person joins the activity.
            if after[0].text == "같이" and noun in {
                "평소", "평상시", "전", "예전", "이전", "저번", "지난번", "작년", "그때", "어제", "지금",
                "다음", "아래", "위", "처음", "결과", "과거", "사례", "내용", "종전",
            }:
                return "Comparison"
            if (after[0].text.startswith(("관계있", "관계없", "상관있", "상관없"))
                    or after[0].text.startswith(("관련되", "관련된", "관련될", "관련돼", "관련됐",
                                                 "연관되", "연관된", "연관될", "연관돼", "연관됐"))
                    or after[0].text in {"관계가", "상관이", "연관이", "관련이"} and len(after) > 1
                    and _pred(after[1]) in {"있", "없", "되"}
                    or parts[-1].tag == "JKG" and after[0].text.startswith(("관계", "관련", "연관"))):
                return "Relation"
            if parts[-1].tag == "JKG" and after[0].morphemes:
                if after[0].morphemes[0].form in _PARTNER | {"교류", "외교", "만남", "모임", "통화"}:
                    return "Company"
                if after[0].morphemes[0].form in {"거리", "차이", "비교"}:
                    return "Comparison"
        if case.tag == "JKB" and (
            (noun.endswith(("동창", "친구", "동창들", "친구들", "학생들", "사람들")) and (
                pred in {"있", "헤어지", "지내"} or (pred == "떨" and any(w.text == "수다를" for w in after))
            )) or (after and after[0].text in {"인터뷰를", "면담을", "상담을"} and pred == "하")
        ):
            return "Company"
        if (case.tag == "JKB" and _PERSON.search(noun) and after and after[0].morphemes
                and after[0].morphemes[0].form in {"모임", "약속", "대화", "만남", "면담", "회의", "통화"}):
            return "Company"
        if case.tag == "JKB" and parts[-1].tag == "JX" and parts[-1].form == "요" and _PERSON.search(noun):
            return "Company"
        if after and _pred(after[0]) in {"같", "비슷", "똑같", "다르", "닮"}:
            return "Comparison"
        # The subject can be a feature shared by the compared objects.
        # Contrast 이거하고 색깔이 같아요 with 빨강하고 파랑이 달라요.
        if (len(after) > 1 and after[0].morphemes and after[0].morphemes[-1].tag == "JKS"
                and after[0].morphemes[0].form in {"색", "색깔", "크기", "모양", "이름", "얼굴", "가격", "값", "높이", "키", "길이", "글씨"}
                and _pred(after[1]) in {"같", "비슷", "똑같", "다르", "닮"}):
            return "Comparison"
        # In 저 반과 학생 수가 같다 the shared property is a compound.
        if (len(after) >= 3 and after[1].text in {"수가", "값이", "모양이", "크기가", "색이", "길이가"}
                and _pred(after[2]) in {"같", "비슷", "똑같", "다르", "닮"}
                and after[0].morphology.get("Bare") and not _PERSON.search(noun)):
            return "Comparison"
        if case.form == "하고" and pred == "어울리" and not _PERSON.search(noun):
            return "Comparison"
        if case.tag == "JC":
            return "List"
        if pred == "떨어지" and _separation(after):
            # 가족하고 멀리 떨어져 있다 sets a point of reference.
            # With 같이 and a fall, the same person can be a companion.
            return "Comparison"
        if pred == "어울리" and _PERSON.search(noun):
            return "Company"
        if after and (_pred(after[0]) in _COMPARED or pred in _COMPARED):
            return "Comparison"
        # 친구와 방을 같이 써요. The shared object can intervene.
        # A coordinated object (책과 공책을 같이 샀어요) has JC above.
        if (case.tag == "JKB" and _PERSON.search(noun) and len(after) >= 2
                and after[0].morphemes and after[0].morphemes[-1].tag == "JKO"
                and after[1].text in {"같이", "함께"}):
            return "Company"
        if after and (_pred(after[0]) in _PARTNER or after[0].text in {"함께", "같이"} or pred in _PARTNER):
            return "Company"
        if pred in {"섞", "합치", "볶", "먹", "붙이"} and not _PERSON.search(noun):
            return "Combination"
        if _PERSON.search(noun) and pred in _MOVE | {"쉬", "자", "먹", "기다리", "놀", "공부", "여행"}:
            return "Company"
        if (pred in {"치", "하"} and _PERSON.search(noun) and after
                and after[0].text in {"볼링을", "골프를", "테니스를", "탁구를", "눈싸움을", "배드민턴을"}):
            return "Company"
        if (pred == "하" and _PERSON.search(noun) and after and after[0].morphemes
                and after[0].morphemes[-1].tag == "JKO"
                and after[0].morphemes[0].form in _PARTNER | {"운동", "축구", "농구", "야구", "수영", "테니스", "탁구", "요리", "산책", "윷놀이"}):
            return "Company"
    if case.form == "까지":
        return _limit(noun, before, pred, after)
    return None
