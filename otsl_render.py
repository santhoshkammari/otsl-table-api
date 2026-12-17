"""Render an OTSL table dict as an HTML table (with merges) and as markdown.

OTSL recap: grid is rows x cols; every position holds one cell token.
fcel/ecel are plain cells; lcel is covered by a horizontal merge (text lives
in the left origin), ucel by a vertical merge (origin above), xcel by a 2-D
span (origin top-left). Renderers expand those origins into colspan/rowspan
and skip covered positions.
"""
import html as _html

H_TOK = ("lcel", "xcel")   # tokens covered horizontally from an origin
V_TOK = ("ucel", "xcel")  # tokens covered vertically from an origin


def _grid(table):
    cols, rows = table.get("cols") or 0, table.get("rows") or 0
    grid, cur = [], []
    for cell in table.get("cells") or []:
        if cell.get("token") == "nl":
            grid.append(cur)
            cur = []
        else:
            cur.append(cell)
    if cur:
        grid.append(cur)
    return cols, rows, grid


def _tok(grid, r, c):
    row = grid[r] if r < len(grid) else []
    return row[c].get("token") if c < len(row) else None


def render_html(table):
    """HTML <table> with colspan/rowspan from the OTSL merge structure."""
    cols, rows, grid = _grid(table)
    covered = set()
    out = ['<table style="border-collapse:collapse;font:13px sans-serif">']
    for r in range(rows):
        row = grid[r] if r < len(grid) else []
        out.append("<tr>")
        for c in range(cols):
            if (r, c) in covered:
                continue
            cell = row[c] if c < len(row) else {}
            tok = cell.get("token")
            text = (cell.get("text") or "") if tok == "fcel" else ""
            colspan = 1
            while c + colspan < cols and _tok(grid, r, c + colspan) in H_TOK:
                colspan += 1
            rowspan = 1
            while r + rowspan < rows and _tok(grid, r + rowspan, c) in V_TOK:
                rowspan += 1
            for rr in range(r, r + rowspan):
                for cc in range(c, c + colspan):
                    if (rr, cc) != (r, c):
                        covered.add((rr, cc))
            attrs = ""
            if colspan > 1:
                attrs += ' colspan="%d"' % colspan
            if rowspan > 1:
                attrs += ' rowspan="%d"' % rowspan
            body = _html.escape(text).replace("\n", "<br>")
            out.append('<td%s style="border:1px solid #999;padding:4px;'
                       'vertical-align:top">%s</td>' % (attrs, body))
        out.append("</tr>")
    out.append("</table>")
    return "\n".join(out)


def render_markdown(table):
    """Markdown pipe table; merged/covered positions render as empty cells."""
    cols, rows, grid = _grid(table)
    lines = []
    for r in range(rows):
        row = grid[r] if r < len(grid) else []
        cells = []
        for c in range(cols):
            cell = row[c] if c < len(row) else {}
            text = (cell.get("text") or "") if cell.get("token") == "fcel" else ""
            cells.append(text.replace("|", "\\|").replace("\n", "<br>"))
        lines.append("| " + " | ".join(cells) + " |")
        if r == 0:
            lines.append("|" + "---|" * cols)
    return "\n".join(lines)