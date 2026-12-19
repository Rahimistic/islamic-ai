"""Minimal deterministic test fixture loader for unit tests and pipeline verification.

NOTE: This is strictly a small engineering test fixture, NOT the production Islamic corpus.
Production corpus ingestion requires explicit manual review and approval manifests.
"""

from __future__ import annotations

from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.models import (
    ApprovalStatus,
    HadithEntry,
    HadithGrading,
    QuranAyah,
    QuranTranslation,
    ScholarlyChunk,
    SourceCategory,
    SourceRecord,
    TafsirPassage,
)
from islamic_ai.text.normalize import sha256_text


def load_test_fixtures(db: KnowledgeDB) -> None:
    """Populate a KnowledgeDB instance with small verified fixtures across AR, UR, EN."""
    sources = [
        SourceRecord(
            source_id="quran_uthmani_tanzil",
            title_ar="القرآن الكريم",
            title_en="The Holy Quran (Uthmani Script)",
            title_ur="قرآن مجید",
            author="Revelation",
            category=SourceCategory.QURAN,
            edition="Tanzil Uthmani Verified",
            approval_status=ApprovalStatus.APPROVED,
        ),
        SourceRecord(
            source_id="quran_tr_sahih_intl",
            title_ar="ترجمة معاني القرآن",
            title_en="Sahih International Translation",
            author="Sahih International",
            category=SourceCategory.QURAN,
            approval_status=ApprovalStatus.APPROVED,
        ),
        SourceRecord(
            source_id="quran_tr_urdu_jalandhari",
            title_ar="ترجمة القرآن بالأردية",
            title_en="Fateh Muhammad Jalandhari Urdu Translation",
            title_ur="فتح محمد جالندھری",
            author="Maulana Fateh Muhammad Jalandhari",
            category=SourceCategory.QURAN,
            approval_status=ApprovalStatus.APPROVED,
        ),
        SourceRecord(
            source_id="hadith_bukhari",
            title_ar="صحيح البخاري",
            title_en="Sahih al-Bukhari",
            title_ur="صحیح بخاری",
            author="Imam Muhammad ibn Ismail al-Bukhari",
            category=SourceCategory.HADITH,
            edition="Darussalam / Al-Sultaniyyah",
            approval_status=ApprovalStatus.APPROVED,
        ),
        SourceRecord(
            source_id="tafsir_ibn_kathir",
            title_ar="تفسير القرآن العظيم",
            title_en="Tafsir Ibn Kathir",
            title_ur="تفسیر ابن کثیر",
            author="Imam Isma'il ibn Kathir",
            category=SourceCategory.TAFSIR,
            edition="Dar Taybah",
            approval_status=ApprovalStatus.APPROVED,
        ),
        SourceRecord(
            source_id="fiqh_comparative_wudu",
            title_ar="الفقه الإسلامي وأدلته",
            title_en="Comparative Fiqh Reference (Test Fixture)",
            author="Classical Madhahib Compendium",
            category=SourceCategory.FIQH,
            edition="Verified Test Edition",
            approval_status=ApprovalStatus.APPROVED,
        ),
        # Explicitly unapproved source to verify strict exclusion
        SourceRecord(
            source_id="unapproved_draft_blog",
            title_ar="مقال غير معتمد",
            title_en="Unverified Internet Article",
            author="Unknown",
            category=SourceCategory.SCHOLARSHIP,
            approval_status=ApprovalStatus.PENDING,
        ),
    ]
    for src in sources:
        db.register_source(src)

    ayah_2_183_uthmani = "يَا أَيُّهَا الَّذِينَ آمَنُوا كُتِبَ عَلَيْكُمُ الصِّيَامُ كَمَا كُتِبَ عَلَى الَّذِينَ مِن قَبْلِكُمْ لَعَلَّكُمْ تَتَّقُونَ"
    ayah_2_183_imlaei = "يا أيها الذين آمنوا كتب عليكم الصيام كما كتب على الذين من قبلكم لعلكم تتقون"
    db.upsert_quran_ayah(
        QuranAyah(
            surah_no=2,
            ayah_no=183,
            surah_name_ar="البقرة",
            surah_name_en="Al-Baqarah",
            text_uthmani=ayah_2_183_uthmani,
            text_imlaei=ayah_2_183_imlaei,
            juz=2,
            revelation_type="Medinan",
            sha256_hash=sha256_text(ayah_2_183_uthmani),
        ),
        source_id="quran_uthmani_tanzil",
    )
    db.add_quran_translation(
        QuranTranslation(
            surah_no=2,
            ayah_no=183,
            language="en",
            translator_name="Sahih International",
            text="O you who have believed, decreed upon you is fasting as it was decreed upon those before you that you may become righteous.",
        ),
        source_id="quran_tr_sahih_intl",
    )
    db.add_quran_translation(
        QuranTranslation(
            surah_no=2,
            ayah_no=183,
            language="ur",
            translator_name="Maulana Fateh Muhammad Jalandhari",
            text="مومنو! تم پر روزے فرض کیے گئے ہیں جس طرح تم سے پہلے لوگوں پر فرض کیے گئے تھے تاکہ تم پرہیزگار بنو۔",
        ),
        source_id="quran_tr_urdu_jalandhari",
    )

    db.upsert_hadith(
        HadithEntry(
            hadith_id="bukhari_1",
            collection_id="bukhari",
            collection_name_en="Sahih al-Bukhari",
            collection_name_ar="صحيح البخاري",
            book_no="1",
            book_name_en="Book of Revelation",
            hadith_no_primary="1",
            matn_ar="إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ، وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى",
            translation_en="Actions are judged by intentions, and every person shall have what they intended.",
            translation_ur="اعمال کا دارومدار نیتوں پر ہے اور ہر شخص کو وہی ملے گا جس کی اس نے نیت کی۔",
            gradings=[
                HadithGrading(grade="Sahih", graded_by="Imam al-Bukhari"),
                HadithGrading(grade="Sahih (Muttafaqun Alayh)", graded_by="Al-Bukhari and Muslim"),
            ],
        ),
        source_id="hadith_bukhari",
    )

    db.upsert_tafsir(
        TafsirPassage(
            tafsir_id="ibnkathir_2_183",
            source_id="tafsir_ibn_kathir",
            surah_no=2,
            ayah_start=183,
            ayah_end=183,
            text_ar="يقول تعالى مخاطباً للمؤمنين من هذه الأمة وآمراً لهم بالصيام وهو الإمساك عن الطعام والشراب والوقاع بنية خالصة لله عز وجل لما فيه من زكاة النفوس وطهارتها.",
            text_en="Allah addresses the believers of this Ummah and commands them to fast—abstaining from food, drink, and marital relations with sincere intention for Allah—for the purification of the soul and attainment of taqwa.",
            text_ur="اللہ تعالیٰ نے اس امت کے مومنوں کو روزے کا حکم دیا ہے تاکہ ان کے نفوس کا تزکیہ ہو اور تقویٰ حاصل ہو۔",
            volume="1",
            page="497",
        )
    )

    # Two distinct madhhab positions on intention (niyyah) in wudu to test Ikhtilaf preservation
    db.upsert_scholarly_chunk(
        ScholarlyChunk(
            chunk_id="fiqh_wudu_niyyah_hanafi",
            source_id="fiqh_comparative_wudu",
            category=SourceCategory.FIQH,
            chapter_hierarchy="Book of Purification > Wudu > Intention (Niyyah)",
            madhhab_tag="Hanafi",
            topic_tags=["wudu", "wuzu", "niyyah", "intention", "وضو", "نیت"],
            language="en",
            text_canonical="In the Hanafi madhhab, intention (niyyah) in wudu is an emphasized Sunnah (Sunnah Mu'akkadah) rather than a fard (obligatory pillar), because wudu is a means to prayer and washing the limbs removes ritual impurity.",
            volume="1",
            page="360",
        )
    )
    db.upsert_scholarly_chunk(
        ScholarlyChunk(
            chunk_id="fiqh_wudu_niyyah_shafii",
            source_id="fiqh_comparative_wudu",
            category=SourceCategory.FIQH,
            chapter_hierarchy="Book of Purification > Wudu > Intention (Niyyah)",
            madhhab_tag="Shafi'i",
            topic_tags=["wudu", "wuzu", "niyyah", "intention", "وضو", "نیت"],
            language="en",
            text_canonical="In the Shafi'i madhhab (as well as the Maliki and Hanbali schools), intention (niyyah) is an obligatory pillar (fard/rukn) of wudu, based on the Hadith 'Actions are by intentions' (Sahih al-Bukhari #1).",
            volume="1",
            page="361",
        )
    )

    # Unapproved chunk — must NEVER be returned when require_approved_sources_only=True
    db.upsert_scholarly_chunk(
        ScholarlyChunk(
            chunk_id="unapproved_secret_claim",
            source_id="unapproved_draft_blog",
            category=SourceCategory.SCHOLARSHIP,
            chapter_hierarchy="Unapproved",
            language="en",
            text_canonical="Unapproved internet speculation about fasting and wudu that must be excluded.",
        )
    )
