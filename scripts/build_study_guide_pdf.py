"""Build a reading PDF from the defense study guide."""
from pathlib import Path
import re, html, textwrap
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, PageBreak, Table, TableStyle, Preformatted, CondPageBreak
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / '.venv/Lib/site-packages/matplotlib/mpl-data/fonts/ttf'
for name, filename in [('Guide','DejaVuSans.ttf'),('Guide-Bold','DejaVuSans-Bold.ttf'),('Guide-Oblique','DejaVuSans-Oblique.ttf'),('Mono','DejaVuSansMono.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(FONT / filename)))
pdfmetrics.registerFontFamily('Guide', normal='Guide', bold='Guide-Bold', italic='Guide-Oblique', boldItalic='Guide-Bold')
navy = colors.HexColor('#064E70')
styles = {
    'body': ParagraphStyle('body', fontName='Guide', fontSize=10.2, leading=15, spaceAfter=8, textColor=colors.HexColor('#172D3A')),
    'h2': ParagraphStyle('h2', fontName='Guide-Bold', fontSize=17, leading=22, spaceBefore=15, spaceAfter=12, textColor=navy, keepWithNext=True),
    'h3': ParagraphStyle('h3', fontName='Guide-Bold', fontSize=12, leading=17, spaceBefore=11, spaceAfter=7, textColor=navy, keepWithNext=True),
    'cell': ParagraphStyle('cell', fontName='Guide', fontSize=8.5, leading=12),
    'code': ParagraphStyle('code', fontName='Mono', fontSize=7.4, leading=10.5, backColor=colors.HexColor('#EDF4F7'), spaceBefore=6, spaceAfter=10),
}
def inline(s):
    s = html.escape(s.replace('\u2011','-').replace('\u2014','-').replace('\u2013','-'))
    s = re.sub(r'`([^`]+)`', r'<font name="Mono">\1</font>', s)
    s = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', s)
    s = re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)', r'<link href="\2" color="#064E70">\1</link>', s)
    return s

class GuideDoc(BaseDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name == 'h2':
            label = f.getPlainText()
            key = 'heading-' + str(self.seq.nextf('heading'))
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(label, key, 0)
            self.notify('TOCEntry', (0, label, self.page, key))

def page_decoration(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFillColor(navy)
    canvas.setFont('Guide', 8)
    canvas.drawString(48, A4[1]-30, 'DETECTOR DE DADOS | Guía para la defensa')
    canvas.drawRightString(A4[0]-48, 25, str(doc.page))
    canvas.restoreState()

def build():
    out = ROOT / 'output/pdf/guia_estudio_defensa.pdf'
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = GuideDoc(str(out), pagesize=A4, leftMargin=48, rightMargin=48, topMargin=52, bottomMargin=46, title='Detector de dados - Guía de estudio y defensa', author='Lautaro Terreno')
    doc.addPageTemplates(PageTemplate(id='guide', frames=[Frame(48,46,A4[0]-96,A4[1]-98,id='main',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)], onPage=page_decoration))
    story = [Spacer(1,95), Paragraph('DETECTOR DE DADOS', ParagraphStyle('cover',fontName='Guide-Bold',fontSize=29,leading=37,textColor=navy)), Spacer(1,20), Paragraph('Guía de estudio y defensa', ParagraphStyle('subtitle',fontName='Guide',fontSize=21,leading=29)), Spacer(1,30), Paragraph('El proyecto completo, sus decisiones y los fundamentos de aprendizaje profundo.', styles['body']), Spacer(1,25), Paragraph('Lautaro Terreno<br/>Aprendizaje Profundo', styles['body']), PageBreak(), Paragraph('Índice', styles['h3'])]
    toc=TableOfContents()
    toc.levelStyles=[ParagraphStyle('toc',fontName='Guide',fontSize=9.5,leading=14,spaceBefore=5,textColor=navy)]
    story += [toc, PageBreak()]
    lines=(ROOT/'docs/guia_estudio_defensa.md').read_text(encoding='utf-8').splitlines()
    i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line or line.startswith('# ') or line=='---':
            i+=1; continue
        if line.startswith('```'):
            code=[]; i+=1
            while i<len(lines) and not lines[i].startswith('```'):
                code.extend(textwrap.wrap(lines[i], width=94, replace_whitespace=False, drop_whitespace=False) or [''])
                i+=1
            story.append(Preformatted('\n'.join(code),styles['code'])); i+=1; continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=lines[i].strip().strip('|').split('|')
                if not all(re.fullmatch(r'[\s:-]+',c) for c in cells):
                    rows.append([Paragraph(inline(c.strip()),styles['cell']) for c in cells])
                i+=1
            n=len(rows[0]); weights=[max(len(re.sub('<[^>]+>','',r[j].text)) for r in rows)**0.55 for j in range(n)]
            widths=[(A4[0]-96)*w/sum(weights) for w in weights]
            table=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DCEAF0')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F4F7F9')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,0),0.6,navy)]))
            story += [table,Spacer(1,10)]; continue
        if line.startswith('## '):
            story += [CondPageBreak(130),Paragraph(inline(line[3:]),styles['h2'])]
        elif line.startswith('### '):
            story.append(Paragraph(inline(line[4:]),styles['h3']))
        else:
            if line.startswith('- '): line='• '+line[2:]
            story.append(Paragraph(inline(line),styles['body']))
        i+=1
    doc.multiBuild(story)
    print(out)

if __name__=='__main__':
    build()
