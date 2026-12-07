import com.aspose.words.Document;

/** Convert a .docx to PDF with Aspose.Words, to preview ScholarOne's proof layout. */
public class Convert {
    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            throw new IllegalArgumentException("Usage: Convert <input.docx> <output.pdf>");
        }
        Document document = new Document(args[0]);
        document.save(args[1]);
        System.out.println("Pages: " + document.getPageCount());
    }
}
