.PHONY: all
all:
	mkdir -p tmp/pdfs output/pdf
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=tmp/pdfs main.tex
	cp tmp/pdfs/main.pdf output/pdf/Folio_Preprint_v1.pdf
