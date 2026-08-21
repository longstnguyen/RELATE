"""Danh sach ngon ngu X-MOD va anh xa sang MIRACL.

Diem mau chot cua ca du an: trong 18 ngon ngu MIRACL, **chi Yoruba (yo) khong nam
trong 81 ngon ngu X-MOD da pretrain**. Nen yo vua la "truly unseen language" doi voi
backbone, vua co san eval set human-annotated -> khong phai tu build benchmark.
"""

# 81 ngon ngu co san language module trong facebook/xmod-base (dung thu tu goc:
# lang_ids index theo VI TRI trong list nay).
XMOD_LANGUAGES = [
    "en_XX", "id_ID", "vi_VN", "ru_RU", "fa_IR", "sv_SE", "ja_XX", "fr_XX", "de_DE", "ro_RO",
    "ko_KR", "hu_HU", "es_XX", "fi_FI", "uk_UA", "da_DK", "pt_XX", "no_XX", "th_TH", "pl_PL",
    "bg_BG", "nl_XX", "zh_CN", "he_IL", "el_GR", "it_IT", "sk_SK", "hr_HR", "tr_TR", "ar_AR",
    "cs_CZ", "lt_LT", "hi_IN", "zh_TW", "ca_ES", "ms_MY", "sl_SI", "lv_LV", "ta_IN", "bn_IN",
    "et_EE", "az_AZ", "sq_AL", "sr_RS", "kk_KZ", "ka_GE", "tl_XX", "ur_PK", "is_IS", "hy_AM",
    "ml_IN", "mk_MK", "be_BY", "la_VA", "te_IN", "eu_ES", "gl_ES", "mn_MN", "kn_IN", "ne_NP",
    "sw_KE", "si_LK", "mr_IN", "af_ZA", "gu_IN", "cy_GB", "eo_EO", "km_KH", "ky_KG", "uz_UZ",
    "ps_AF", "pa_IN", "ga_IE", "ha_NG", "am_ET", "lo_LA", "ku_TR", "so_SO", "my_MM", "or_IN",
    "sa_IN",
]

# 18 ngon ngu MIRACL -> ma X-MOD tuong ung (None = X-MOD chua tung thay).
MIRACL_TO_XMOD = {
    "ar": "ar_AR", "bn": "bn_IN", "en": "en_XX", "es": "es_XX", "fa": "fa_IR",
    "fi": "fi_FI", "fr": "fr_XX", "hi": "hi_IN", "id": "id_ID", "ja": "ja_XX",
    "ko": "ko_KR", "ru": "ru_RU", "sw": "sw_KE", "te": "te_IN", "th": "th_TH",
    "zh": "zh_CN", "de": "de_DE",
    "yo": None,  # <-- UNSEEN. Ly do ton tai cua du an.
}

# Ma ta dat cho language module MOI (quy uoc <iso>_<COUNTRY> cua X-MOD).
#
# Doi qua bien moi truong de chay thi nghiem "gia vo unseen":
#   XIR_TARGET_LANG=sw_NEW XIR_TARGET_MIRACL=sw
#
# Thi nghiem do la don bay manh nhat cua setup nay: X-MOD CO SAN module sw_KE
# duoc co-pretrain day du. Neu ta gia vo Swahili chua tung thay, train mot module
# sw_NEW bang method cua ta, roi so voi sw_KE that, ta tra loi duoc cau hoi
# "module them-sau dat bao nhieu % chat luong cua module can pretrain day du?".
# Day la MOC TREN TUYET DOI, khong phai so voi mot baseline yeu — va khong the
# lam duoc neu khong co backbone modular co san module that de doi chieu.
import os

TARGET_LANG = os.environ.get("XIR_TARGET_LANG", "yo_NG")
TARGET_MIRACL = os.environ.get("XIR_TARGET_MIRACL", "yo")

# Module that tuong ung, dung lam moc tren khi chay che do "gia vo unseen".
# None = ngon ngu that su chua tung thay (truong hop Yoruba).
ORACLE_MODULE = os.environ.get("XIR_ORACLE_MODULE") or None

# Ngon ngu nguon de train retrieval head.
SOURCE_LANG = "en_XX"

# Donor de khoi tao module moi thay vi random.
#   ha_NG  - Hausa, cung Nigeria, cung chu Latin co dau phu
#   sw_KE  - Swahili, cung he Niger-Congo
#   en_XX  - nguon cua retrieval head, hidden state von da tuong thich nhat
DONOR_CANDIDATES = ["ha_NG", "sw_KE", "en_XX"]
DEFAULT_DONOR = "ha_NG"

# Ngon ngu "seen" dung lam control: co trong CA MIRACL lan X-MOD.
# sw = African low-resource co module san -> doi chung sat nhat voi yo.
CONTROL_LANGS = ["sw", "te", "bn", "fi", "ru"]


def miracl_langs_in_xmod() -> list[str]:
    return [k for k, v in MIRACL_TO_XMOD.items() if v is not None]


def miracl_langs_unseen() -> list[str]:
    return [k for k, v in MIRACL_TO_XMOD.items() if v is None]


def lang_id(language: str, languages: list[str]) -> int:
    """lang_ids ma X-MOD dung = vi tri trong config.languages."""
    return languages.index(language)
