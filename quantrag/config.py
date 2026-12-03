"""Settings shared by the modules that talk to outside services.

``USER_AGENT`` is sent with every request to the Wikipedia API (``quantrag.fetch``). Wikimedia
asks every client to identify itself with a name and a way to reach its operator, and with
urllib's default User-Agent our requests were refused with HTTP 403 Forbidden. Ours names the
project and links to its repository, and contains no personal details.

Database settings are deliberately not here: they live in ``.env`` (ignored by git) and are read
by ``quantrag.db``, so no password is ever written in the code.
"""

USER_AGENT = "QuantRAG-student-project/0.1 (https://github.com/rebekacaka/-mariadb-quant-vector-rag)"

#A User-Agent is an HTTP header, a string of text that your code sends to a web server, for not having an error and allowing you when 
#you are trying to s script through their firewall without throwing an HTTP 403 Forbidden error.
