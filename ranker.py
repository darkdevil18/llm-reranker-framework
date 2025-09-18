import pickle
from datasets import load_from_disk
from book_ranker import BookReRanker

import gradio as gr


with open("data/mappings/title_to_details.pkl", "rb") as f:
    title_to_details = pickle.load(f)

all_titles = list(title_to_details.keys())


def search_books(query):
    if not query:
        return gr.update(choices=[], value=None)
    matches = [title for title in all_titles if query.lower() in title.lower()][:5]
    return gr.update(choices=matches, value=None)


def add_book_to_selection(book, current_selections):
    if book and book not in current_selections and len(current_selections) < 10:
        current_selections.append(book)
    return current_selections


def format_for_display(book_list):
    return [[book] for book in book_list]


def remove_book(book_title, current_selections):
    if book_title in current_selections:
        current_selections.remove(book_title)
    return current_selections


def rank_books(preference, book_selections):
    if not book_selections:
        return "## Please select at least one book"

    books_to_rank = [title_to_details[title] for title in book_selections]

    ranker = BookReRanker()
    ranked_books = ranker.rerank(preference, books_to_rank)

    result = ["## Ranked Books\n\n"]
    for i, book in enumerate(ranked_books, 1):
        result.append(f"{i}. **{book['title']}**")
        # if 'author' in details and details['authors']:
        #     result.append(f" by {details['author']}")
        # if 'year' in details and details['year']:
        #     result.append(f" ({details['year']})")
        result.append("\n\n")

    return "".join(result)


def create_app():
    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        selected_books = gr.State([])

        gr.Markdown("# 📚 Book Ranker")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### 1. Search and Select (Max 10)")
                search_input = gr.Textbox(
                    placeholder="Type to search from 2M+ books...",
                    label="Search Book Title",
                )
                search_results = gr.Radio(
                    label="Matching Results (Click to Add)",
                    choices=[],
                    interactive=True,
                )
                selected_display = gr.DataFrame(
                    headers=["Selected Books"], datatype=["str"], interactive=False
                )

                gr.Markdown("### 2. Click to Remove from Selection")
                removal_radio = gr.Radio(
                    label="Selected Books (Click to Remove)",
                    choices=[],
                    interactive=True,
                )

                gr.Markdown("### 3. Set Ranking Preference")
                preference = gr.Textbox(
                    placeholder="e.g. I like romantice fictions.",
                    label="Ranking Criteria",
                )
                rank_btn = gr.Button("Rank Books", variant="primary")

            with gr.Column():
                results = gr.Markdown("# Your Rankings Will Appear Here")

        # 🔍 Search
        search_input.change(
            fn=search_books, inputs=search_input, outputs=search_results
        )

        # ➕ Add book
        search_results.change(
            fn=add_book_to_selection,
            inputs=[search_results, selected_books],
            outputs=selected_books,
        ).then(
            fn=format_for_display, inputs=selected_books, outputs=selected_display
        ).then(
            fn=lambda books: gr.update(choices=books, value=None),
            inputs=selected_books,
            outputs=removal_radio,
        )

        # ❌ Remove book by clicking
        removal_radio.change(
            fn=remove_book,
            inputs=[removal_radio, selected_books],
            outputs=selected_books,
        ).then(
            fn=format_for_display, inputs=selected_books, outputs=selected_display
        ).then(
            fn=lambda books: gr.update(choices=books, value=None),
            inputs=selected_books,
            outputs=removal_radio,
        )

        # 🏆 Rank books
        rank_btn.click(
            fn=rank_books, inputs=[preference, selected_books], outputs=results
        )

    return demo


if __name__ == "__main__":
    app = create_app()
    app.launch()
