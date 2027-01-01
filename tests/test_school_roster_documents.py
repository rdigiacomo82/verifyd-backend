"""Contract tests for Principal-only roster document preview."""
import io
import inspect
import unittest
import asyncio
from unittest.mock import patch
from fastapi import HTTPException, UploadFile
from docx import Document
from reportlab.pdfgen import canvas
import trust_voice_school_roster_documents as roster_documents


class SchoolRosterDocumentParserTests(unittest.TestCase):
    @staticmethod
    def word(*tables):
        doc=Document()
        for data in tables:
            table=doc.add_table(rows=len(data),cols=len(data[0]))
            for cells,row in zip(data,table.rows):
                for value,cell in zip(cells,row.cells):
                    cell.text=value
        out=io.BytesIO()
        doc.save(out)
        return out.getvalue()

    @staticmethod
    def pdf(*pages):
        out=io.BytesIO()
        doc=canvas.Canvas(out,pagesize=(612,792))
        for page in pages:
            doc.setFont("Courier",10)
            for i,line in enumerate(page):
                doc.drawString(40,750-i*20,line)
            doc.showPage()
        doc.save()
        return out.getvalue()

    def test_word_incomplete_student_blocks_entire_file(self):
        header=["Student ID","First Name","Last Name","Primary Guardian Email"]
        complete=["REG001","Anne","Taylor","someone@example.invalid"]
        for partial,field in [(["REG002","Jay","",""],"last name"),
                              (["REG003","","Olsen",""],"first name"),
                              (["","","","secret@example.invalid"],"student ID")]:
            with self.subTest(field=field):
                raw=self.word([header,complete],[header,[""]*4,partial])
                with self.assertRaisesRegex(ValueError,f"Word table 2, row 3 .*{field}") as err:
                    roster_documents._docx_rows(raw)
                self.assertNotIn("secret",str(err.exception))

    def test_document_names_match_managed_roster_length(self):
        header=["Student Number","First Name","Last Name"]
        good=["ABC","A"*60,"Last"]
        self.assertEqual(roster_documents._collect_rows([header,good])[0]["first_name"],good[1])
        for field in (1,2):
            invalid=list(good)
            invalid[field]="A"*61
            with self.assertRaisesRegex(ValueError,"row 2 .*60 characters"):
                roster_documents._collect_rows([header,invalid])

    def test_word_student_limit_is_for_the_whole_document(self):
        header=["Student Number","First Name","Last Name"]
        raw=self.word([header,["ABC","Pat","Lee"]],[header,["DEF","Taylor","Sample"]])
        with patch.object(roster_documents,"_MAX_STUDENTS",1):
            with self.assertRaisesRegex(ValueError,"roster_too_large_split_into_files"):
                roster_documents._docx_rows(raw)

    def test_repeat_aliases_and_competing_ids_block_import(self):
        for left,right in [("local_ref","school_ref"),("Roster Reference","Student ID"),
                           ("Primary Guardian Email","primary_guardian_email"),
                           ("Backup Guardian Email","Second Guardian Email")]:
            with self.subTest(left=left):
                data=[["Student ID","First Name","Last Name",left,right],
                      ["REG001","Lee","Taylor","one@example.invalid","two@example.invalid"]]
                with self.assertRaisesRegex(ValueError,"Word table 1, row 1 .*repeated"):
                    roster_documents._docx_rows(self.word(data))
        with self.assertRaisesRegex(ValueError,"PDF page 1, row 1 .*repeated"):
            roster_documents._pdf_rows(self.pdf(["local_ref|school_ref|First Name|Last Name"]))

    def test_pdf_incomplete_and_shifted_rows_fail_with_location(self):
        header="Student ID | First Name | Last Name | Primary Guardian Email"
        valid="REG001 | Alex | Taylor | example@example.invalid"
        for partial in ["REG002 | Maria | | parent@example.invalid",
                        "REG003 | Jay | other@example.invalid",
                        "REG004","| | | contact@example.invalid","REG005 | Jill | ",
                        "REG006 | Jay | Smith | | extra", "REG007,Jay,Smith,parent@example.invalid",
                        "school_ref | First Name |  | Primary Guardian Email"]:
            with self.subTest(partial=partial):
                with self.assertRaisesRegex(ValueError,"PDF page 1, row 3") as err:
                    roster_documents._pdf_rows(self.pdf([header,valid,partial]))
                self.assertNotIn("@",str(err.exception))

    def test_headerless_word_continuation_is_not_silently_ignored(self):
        first=[["Student ID","First Name","Last Name"],["REG001","Alex","Lee"]]
        with self.assertRaisesRegex(ValueError,"Word table 2, row 1 .*header"):
            roster_documents._docx_rows(self.word(first,[["REG002","",""]]))
        with self.assertRaisesRegex(ValueError,"Word table 2, row 1 .*header"):
            roster_documents._docx_rows(self.word(first,[["REG002","Jay"]]))

    def test_mixed_pdf_cannot_lose_an_image_only_page(self):
        from PIL import Image
        from reportlab.lib.utils import ImageReader
        out=io.BytesIO()
        doc=canvas.Canvas(out)
        doc.drawString(40,750,"Student ID | First Name | Last Name")
        doc.drawString(40,730,"REG001 | Alex | Lee")
        doc.showPage()
        doc.drawImage(ImageReader(Image.new("RGB",(4,4),"black")),40,600,200,100)
        doc.drawString(40,30,"Page 2 of 2")
        doc.showPage()
        doc.save()
        with self.assertRaisesRegex(ValueError,"PDF page 2 .*image"):
            roster_documents._pdf_rows(out.getvalue())

    def test_pdf_csv_and_layout_columns_preserve_names(self):
        for header,data in [("Student ID, First Name, Last Name",'REG001, Alex, "Lee, Jr."'),
                            ("Student ID     First Name     Last Name","REG001         Alex           Lee, Jr.")]:
            with self.subTest(header=header):
                rows=roster_documents._pdf_rows(self.pdf([header,data]))
                self.assertEqual(rows[0]["last_name"],"Lee, Jr.")

    def test_pdf_continuations_and_repeated_headers(self):
        pages=[["School roster","Student ID | First Name | Last Name","REG001 | Alex | Taylor","Page 1 of 3"],
               ["REG002 | Kai | Lee","Page 2 of 3"],
               ["Surname | Given Name | School Ref","Smith | Morgan | REG003","Page 3 of 3"]]
        rows=roster_documents._pdf_rows(self.pdf(*pages))
        self.assertEqual([(r["local_ref"],r["last_name"]) for r in rows],
                         [("REG001","Taylor"),("REG002","Lee"),("REG003","Smith")])
        with self.assertRaisesRegex(ValueError,"PDF page 2, row 1"):
            roster_documents._pdf_rows(self.pdf(pages[0],["REG002 | Kai | "]))

    def test_document_error_returns_422_after_scan_without_partial_preview(self):
        raw=self.pdf(["Student ID | First Name | Last Name","REG001 | Alex | Lee","REG002 | Jay | "])
        upload=UploadFile(filename="students.pdf",file=io.BytesIO(raw))
        with patch.object(roster_documents,"get_db"),patch.object(roster_documents,"_actor",return_value={"id":"p"}), \
                patch.object(roster_documents,"_require_enrollment_enabled"),patch.object(roster_documents,"_school_admin"), \
                patch.object(roster_documents,"require_bytes_scan") as scan:
            with self.assertRaises(HTTPException) as err:
                asyncio.run(roster_documents.parse_school_roster_document("school",upload,"p"))
            scan.assert_awaited_once_with("SAFETY_ROSTER_DOCUMENT",raw)
            self.assertEqual(err.exception.status_code,422)
            self.assertIn("PDF page 1, row 3",err.exception.detail["error"])
            self.assertNotIn("rows",err.exception.detail)

    def test_word_table_maps_school_student_columns(self):
        document=Document()
        table=document.add_table(rows=1, cols=5)
        for cell,value in zip(table.rows[0].cells,
            ["Student ID","First Name","Last Name","Primary Guardian Email","Backup Guardian Email"]):
            cell.text=value
        cells=table.add_row().cells
        for cell,value in zip(cells,
            ["DEMO1001","Taylor","Example","primary@example.test","backup@example.test"]):
            cell.text=value
        output=io.BytesIO()
        document.save(output)
        rows=roster_documents._docx_rows(output.getvalue())
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["local_ref"],"DEMO1001")
        self.assertEqual(rows[0]["first_name"],"Taylor")
        self.assertEqual(rows[0]["last_name"],"Example")
        self.assertEqual(rows[0]["primary_guardian_email"],"primary@example.test")
        self.assertEqual(rows[0]["backup_guardian_email"],"backup@example.test")

    def test_scanned_pdf_is_not_interpreted_as_student_record(self):
        output=io.BytesIO()
        doc=canvas.Canvas(output,pagesize=(612,792))
        doc.drawString(70,700,"A non-tabular school letter is not a roster")
        doc.showPage()
        doc.save()
        self.assertEqual(roster_documents._pdf_rows(output.getvalue()),[])

    def test_pipe_separated_text_pdf_with_headers(self):
        output=io.BytesIO()
        doc=canvas.Canvas(output,pagesize=(612,792))
        doc.setFont("Courier",10)
        doc.drawString(40,750,"local_ref | first_name | last_name")
        doc.drawString(40,730,"DEMO101 | Jordan | Example")
        doc.showPage()
        doc.save()
        rows=roster_documents._pdf_rows(output.getvalue())
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["local_ref"],"DEMO101")
        self.assertEqual(rows[0]["first_name"],"Jordan")
        self.assertEqual(rows[0]["last_name"],"Example")

    def test_rejects_duplicate_ambiguous_headers_and_invalid_ids(self):
        with self.assertRaises(ValueError):
            roster_documents._map_header(["student id","local_ref","first name","last name"])
        with self.assertRaises(ValueError):
            roster_documents._collect_rows([
                ["local_ref","first_name","last_name"],
                ["student 001","James","Example"]])

    def test_endpoint_restricts_school_access_and_is_preview_only(self):
        src=inspect.getsource(roster_documents.parse_school_roster_document)
        self.assertIn("_require_enrollment_enabled",src)
        self.assertIn("_school_admin",src)
        self.assertIn("await file.read(_MAX_BYTES+1)",src)
        self.assertIn('"preview_only":True',src)
        self.assertIn('"stored":False',src)
        self.assertIn('"messages_sent":False',src)
        self.assertNotIn("INSERT INTO",src)
        self.assertNotIn("send_invitation",src)


if __name__=="__main__":
    unittest.main()
