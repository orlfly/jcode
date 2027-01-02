;;; jcode-emacs-info-windows.el --- overview/memory/commits info windows -*- lexical-binding: t; -*-

;;; Commentary:

;; Read-only floating information windows for jcode-emacs:
;; `*jcode-overview*' (local session/runtime state),
;; `*jcode-memory*' (runtime_command "memory") and
;; `*jcode-commits*' (local `git log' for the session working dir).

;;; Code:

(require 'cl-lib)
(require 'subr-x)
(require 'json)
(require 'button)
(require 'jcode-emacs-session)
(require 'jcode-emacs-protocol)
(require 'jcode-emacs-panels)

(defconst jcode-emacs-info-overview-buffer-name "*jcode-overview*"
  "Buffer name for the session overview window.")
(defconst jcode-emacs-info-memory-buffer-name "*jcode-memory*"
  "Buffer name for the memory runtime-command window.")
(defconst jcode-emacs-info-commits-buffer-name "*jcode-commits*"
  "Buffer name for the git commits window.")

(defvar-local jcode-emacs-info--kind nil
  "Kind of the current info buffer: `overview', `memory' or `commits'.")
(defvar-local jcode-emacs-info--session nil
  "Session struct associated with the current info buffer.")

(defvar jcode-emacs-use-posframe nil
  "When non-nil, show info windows in a posframe child frame.
Effective only when the posframe package is installed and Emacs runs
in graphical mode; otherwise info windows fall back to normal
`display-buffer' behavior.  The variable is `defcustom'-ed in
`jcode-emacs.el'.")

(defvar jcode-emacs-info--posframe-buffers nil
  "List of buffers currently shown in jcode info posframes.
Each info kind (overview/memory/commits) gets its own floating
frame, mirroring the TUI's simultaneous widgets; frames stack
vertically so they do not overlap.")

(declare-function posframe-show "posframe")
(declare-function posframe-hide "posframe")
(defvar posframe--frame nil
  "Posframe's child frame; buffer-local in posframe buffers.")
(defvar posframe--last-poshandler-info nil
  "Posframe's position-cache key; defined by posframe.")

(defun jcode-emacs-info--posframe-poshandler (info)
  "Position the info posframe at the transcript window's right edge.
The transcript (chat) window of the current session is the anchor:
the posframe's right edge hugs the transcript window's right edge,
regardless of how the frame layout changes.  Falls back to the
selected window, then to the frame's top-right corner.
Also invalidates posframe's position cache so every show call
recomputes from live window edges."
  ;; Defeat posframe's equal-based position cache: rotating the stored
  ;; info forces the next show to invoke this handler again.
  (setq posframe--last-poshandler-info nil)
  (let* ((frame-w (plist-get info :parent-frame-width))
         (frame-h (plist-get info :parent-frame-height))
         (w (plist-get info :posframe-width))
         (h (plist-get info :posframe-height))
         (anchor (jcode-emacs-info--anchor-window-right-x))
         (x (max 8 (- (or anchor (- frame-w 8)) w)))
         ;; Stack visible info posframes vertically under the anchor
         ;; top so multiple floats do not cover each other.
         (stacked (remq
                   (plist-get info :posframe-buffer)
                   (seq-filter #'buffer-live-p
                               jcode-emacs-info--posframe-buffers)))
         (stack-px (apply #'+ 0
                          (mapcar (lambda (other)
                                    (+ (with-current-buffer other
                                         (count-lines (point-min) (point-max)))
                                       4))
                                  stacked)))
         (base-y (let ((top (jcode-emacs-info--anchor-window-top-y)))
                   (if top
                       (min (max 0 top) (max 0 (- frame-h 100)))
                     (min 40 (max 8 (/ frame-h 20))))))
         (y (min (max 0 (- frame-h h 8))
                 (max 8 (+ base-y stack-px)))))
    (cons x y)))

(defvar-local jcode-emacs-info--anchor-window nil
  "Window the info posframe is currently anchored to, or nil.
Splitting a window clones it and keeps it displaying the same
buffer; the parameter marks which clone the posframe follows.")

(defun jcode-emacs-info--mark-anchor-window (win)
  "Mark WIN as the anchor window for the info posframe."
  (setq jcode-emacs-info--anchor-window win)
  (when (window-live-p win)
    (set-window-parameter win 'jcode-emacs-info-anchor t)))

(defun jcode-emacs-info--transcript-window ()
  "Return the window anchoring the info posframe, or nil.
Prefers the window explicitly marked as the anchor (so emacs
splits keep the binding), then any window showing the current
session's transcript buffer.  A dead marked window falls back to
re-anchoring on the remaining transcript windows."
  (when (fboundp 'jcode-emacs-session-current)
    (let ((session (jcode-emacs-session-current)))
      (when (jcode-emacs--session-p session)
        (let ((marked (and (window-live-p jcode-emacs-info--anchor-window)
                           (eq (window-frame jcode-emacs-info--anchor-window)
                               (selected-frame))
                           (window-parameter jcode-emacs-info--anchor-window
                                             'jcode-emacs-info-anchor)
                           jcode-emacs-info--anchor-window)))
          (or marked
              (let ((buf (jcode-emacs--session-buffer session)))
                (when (and (buffer-live-p buf)
                           (window-live-p (get-buffer-window buf)))
                  (let ((win (get-buffer-window buf)))
                    (jcode-emacs-info--mark-anchor-window win)
                    win)))))))))

(defun jcode-emacs-info--anchor-window-right-x ()
  "Return the anchor window's right edge in pixels, or nil."
  (let ((win (or (jcode-emacs-info--transcript-window)
                 (selected-window))))
    (when (window-live-p win)
      (nth 2 (window-pixel-edges win)))))

(defun jcode-emacs-info--anchor-window-top-y ()
  "Return the anchor window's top edge in pixels, or nil."
  (let ((win (or (jcode-emacs-info--transcript-window)
                 (selected-window))))
    (when (window-live-p win)
      (nth 1 (window-pixel-edges win)))))

(defun jcode-emacs-info--posframe-available-p ()
  "Return non-nil when posframe can be used to show info windows."
  (and jcode-emacs-use-posframe
       (or (fboundp 'posframe-show)
           (and (eq jcode-emacs-use-posframe 'auto)
                (ignore-errors (require 'posframe nil t))
                (fboundp 'posframe-show)))
       (display-graphic-p)))

(defun jcode-emacs-info--posframe-hide ()
  "Hide every jcode info posframe."
  (dolist (buf jcode-emacs-info--posframe-buffers)
    (when (and (fboundp 'posframe-hide) (buffer-live-p buf))
      (ignore-errors (posframe-hide buf))))
  (setq jcode-emacs-info--posframe-buffers nil))

(defun jcode-emacs-info--posframe-hide-one (buf)
  "Hide the info posframe showing BUF, if any."
  (when (and (fboundp 'posframe-hide) (buffer-live-p buf))
    (ignore-errors (posframe-hide buf)))
  (setq jcode-emacs-info--posframe-buffers
        (delete buf jcode-emacs-info--posframe-buffers)))

(defvar jcode-emacs-auto-info-windows '(overview)
  "Info windows to open automatically on session open/switch.
This variable is `defcustom'-ed in `jcode-emacs.el'.")

(defvar jcode-emacs-info--auto-opened-session nil
  "Session for which automatic info windows were last opened.
Repeated `jcode-emacs-sessions-show' calls for the same session do not
reopen windows the user closed; opening or switching to another session
triggers the automatic windows again.")

(defun jcode-emacs-info--auto-kinds ()
  "Return the deduplicated list of configured automatic info kinds."
  (let ((value (if (boundp 'jcode-emacs-auto-info-windows)
                   jcode-emacs-auto-info-windows
                 '(overview))))
    (delete-dups (copy-sequence (append value nil)))))

(defun jcode-emacs-info--buffer-name-for-kind (kind)
  "Return the info buffer name for KIND, or nil."
  (pcase kind
    ('overview jcode-emacs-info-overview-buffer-name)
    ('memory jcode-emacs-info-memory-buffer-name)
    ('commits jcode-emacs-info-commits-buffer-name)
    (_ nil)))

(defvar jcode-emacs-info-mode-map
  (let ((map (make-sparse-keymap)))
    (set-keymap-parent map special-mode-map)
    (define-key map (kbd "q") #'quit-window)
    (define-key map (kbd "g") #'jcode-emacs-info-refresh)
    map)
  "Keymap for `jcode-emacs-info-mode': `q' closes, `g' refreshes.")

(define-derived-mode jcode-emacs-info-mode special-mode "jcode-info"
  "Major mode for read-only jcode info windows.
\\{jcode-emacs-info-mode-map}"
  (setq buffer-read-only t)
  (setq-local jcode-emacs-info--kind nil)
  (setq-local jcode-emacs-info--session nil))

;;; Helpers

(defun jcode-emacs-info--resolve-session (session)
  "Return SESSION struct, a session id string lookup, or the current session."
  (let ((resolved (cond
                   ((jcode-emacs--session-p session) session)
                   ((stringp session) (jcode-emacs-session-get session))
                   (t (jcode-emacs-session-current)))))
    (unless resolved
      (user-error "jcode-emacs: no current session; run M-x jcode-emacs first"))
    resolved))

(defun jcode-emacs-info--get (obj key)
  "Return KEY from hash table OBJ or nil."
  (and (hash-table-p obj) (gethash key obj)))

(defun jcode-emacs-info--value (value)
  "Return a concise readable string for VALUE."
  (cond
   ((null value) "")
   ((stringp value) value)
   ((numberp value) (number-to-string value))
   ((eq value t) "true")
   ((memq value '(:false :json-false false)) "false")
   ((symbolp value) (symbol-name value))
   ((hash-table-p value) (jcode-emacs-info--json value))
   ((listp value)
    (mapconcat #'jcode-emacs-info--value (append value nil) ", "))
   (t (format "%s" value))))

(defun jcode-emacs-info--json (obj)
  "Return a pretty JSON string for OBJ, falling back to printed form."
  (condition-case nil
      (with-temp-buffer
        (insert (json-encode obj))
        (when (fboundp 'json-pretty-print)
          (json-pretty-print (point-min) (point-max)))
        (buffer-string))
    (error (format "%S" obj))))

(defun jcode-emacs-info--prepare-buffer (name kind session)
  "Prepare read-only buffer NAME for KIND and SESSION and return it."
  (let ((buf (get-buffer-create name)))
    (with-current-buffer buf
      (unless (derived-mode-p 'jcode-emacs-info-mode)
        (jcode-emacs-info-mode))
      (setq-local jcode-emacs-info--kind kind)
      (setq-local jcode-emacs-info--session session)
      (let ((dir (and session (jcode-emacs--session-working-dir session))))
        (when (and (stringp dir)
                   (not (string-empty-p dir))
                   (file-directory-p dir))
          (setq-local default-directory (file-name-as-directory dir)))))
    buf))

(defun jcode-emacs-info--write (buf text)
  "Replace BUF contents with TEXT, preserving read-only mode."
  (with-current-buffer buf
    (let ((inhibit-read-only t))
      (erase-buffer)
      (insert text)
      (goto-char (point-min))))
  buf)

(defun jcode-emacs-info--pop-up-without-replacing (buf)
  "Display BUF in a new window without selecting it or replacing buffers.
Returns the new window, or nil (with a message) when the frame cannot
be split safely."
  (let* ((selected (selected-window))
         (min-height (max 1 window-min-height))
         (candidates
          (cl-remove-if-not
           (lambda (win)
             (and (not (eq win selected))
                  (not (window-parameter win 'window-side))
                  (not (window-minibuffer-p win))
                  (>= (window-total-height win) (* 2 min-height))))
           (window-list (selected-frame) 'nomini)))
         (sorted (sort candidates
                       (lambda (a b)
                         (> (* (window-total-height a) (window-total-width a))
                            (* (window-total-height b) (window-total-width b))))))
         (target (or (car sorted)
                     (and (not (window-parameter selected 'window-side))
                          (not (window-minibuffer-p selected))
                          (>= (window-total-height selected) (* 2 min-height))
                          selected))))
    (if (not target)
        (progn
          (message "jcode-emacs: frame too small to open info window")
          nil)
      (let ((new (condition-case err
                     (split-window target nil 'below)
                   (error
                    (message "jcode-emacs: cannot open info window: %s"
                             (error-message-string err))
                    nil))))
        (when (window-live-p new)
          (set-window-buffer new buf))
        (when (window-live-p new) new)))))

(defun jcode-emacs-info--display (buf &optional no-select)
  "Display BUF interactively as a floating info window.
If BUF is already shown in a window, reuse and select that window
instead of calling `display-buffer', so refreshing does not replace a
neighbouring session input/transcript window.  With NO-SELECT non-nil
display the window without moving focus.  Display failures degrade to a
message instead of signaling."
  (unless noninteractive
    (let ((existing (get-buffer-window buf)))
      (cond
       ((jcode-emacs-info--posframe-available-p)
        ;; Bind the posframe to the transcript window as it looks right
        ;; now, so later emacs splits keep following this anchor.
        (when-let ((win (jcode-emacs-info--transcript-window)))
          (jcode-emacs-info--mark-anchor-window win))
        (jcode-emacs-info--posframe-display buf))
       (existing
        (unless no-select
          (select-window existing)))
       (no-select
        (jcode-emacs-info--pop-up-without-replacing buf))
       (t
        (let ((win (condition-case err
                       (display-buffer
                        buf '((display-buffer-reuse-window
                                display-buffer-pop-up-window)
                              (inhibit-same-window . t)))
                     (error
                      (message "jcode-emacs: cannot display info window: %s"
                               (error-message-string err))
                      nil))))
          (when (window-live-p win)
            (select-window win)))))))
  buf)

(defun jcode-emacs-info--posframe-display (buf)
  "Show BUF in a posframe child frame anchored near the frame's top-right.
Only one info posframe is visible at a time; a posframe showing another
info buffer is hidden first.  On posframe errors degrade to a normal
window split so the content remains visible.  Returns BUF."
  ;; Keep other info posframes visible; each kind floats on its own.
  (jcode-emacs-info--posframe-hide-one buf)
  (let* ((text (with-current-buffer buf (buffer-string)))
         (lines (split-string text "\n" t))
         ;; Content-driven width, clamped to a narrow floating card.
         (content-cols (apply #'max 24
                              (mapcar (lambda (line)
                                        (+ (string-width line) 3))
                                      lines)))
         (frame-cols (or (ignore-errors (frame-width)) 120))
         (max-cols (min 48 (max 24 (/ frame-cols 3))))
         (width (min max-cols content-cols))
         ;; Height follows content, clamped to what fits the frame.
         (frame-rows (or (ignore-errors (frame-height)) 40))
         (max-rows (max 8 (- frame-rows 4)))
         (height (min max-rows (max 4 (+ 2 (length lines))))))
    (condition-case err
        (progn
          ;; Integer position keeps posframe's internal arithmetic
          ;; happy; the handler below defeats the position cache.
          (posframe-show
           buf
           :position '(0 . 0)
           :poshandler #'jcode-emacs-info--posframe-poshandler
           :min-width width
           :max-width max-cols
           :min-height height
           :max-height max-rows
           :border-width 1
           :border-color "gray40"
           :internal-border-width 1
           :accept-focus nil)
          (setq jcode-emacs-info--posframe-buffers
                (cons buf (delete buf jcode-emacs-info--posframe-buffers))))
      (error
       (message "jcode-emacs: posframe display failed: %s"
                (error-message-string err))
       (jcode-emacs-info--pop-up-without-replacing buf))))
  buf)

(defun jcode-emacs-info--display-result (buf display)
  "Display BUF according to DISPLAY mode and return BUF.
DISPLAY nil selects the window, `no-select' shows without selecting,
and `none' leaves display untouched."
  (cond
   ((eq display 'none) buf)
   ((eq display 'no-select)
    (jcode-emacs-info--display buf t))
   (t (jcode-emacs-info--display buf))))

;;; Overview

(defun jcode-emacs-info--format-overview (session)
  "Render SESSION state into the overview text.
Mirrors the TUI Overview widget's rotating sections: Runtime rows,
memory, todos and context usage.  Returns a TUI-style plain-text
body without a redundant title or session id preamble."
  (let* ((conn (jcode-emacs--session-connection session))
         (usage (jcode-emacs--session-usage session))
         (cap (jcode-emacs--session-context-cap session))
         (used (cond
                ((numberp (jcode-emacs-info--get usage "prompt_tokens"))
                 (jcode-emacs-info--get usage "prompt_tokens"))
                ((numberp (jcode-emacs-info--get usage "input"))
                 (jcode-emacs-info--get usage "input"))
                (t nil)))
         (todos-snapshot (jcode-emacs--session-todos session))
         (todos (append (jcode-emacs-info--get todos-snapshot "todos") nil))
         (done-count (cl-count-if
                      (lambda (todo)
                        (member (jcode-emacs-info--get todo "status")
                                '("completed" "done" "cancelled")))
                      todos))
         (runtime (jcode-emacs--session-runtime-info session))
         (caps (jcode-emacs--connection-capabilities conn))
         (model (or (jcode-emacs-info--get runtime "model")
                    (jcode-emacs--session-model session)))
         (provider (or (jcode-emacs-info--get runtime "provider")
                       (jcode-emacs--session-provider session)))
         (effort (or (jcode-emacs-info--get runtime "reasoning_effort")
                     (jcode-emacs--session-reasoning-effort session)))
         (auth (jcode-emacs-info--get runtime "auth_method"))
         (acct (jcode-emacs-info--get runtime "account_label"))
         (ctx-pct (when (and (numberp used) (numberp cap) (> cap 0))
                    (/ (* used 100) cap)))
         (dir (jcode-emacs--session-working-dir session))
         (branch (jcode-emacs-info--git-branch dir))
         (bg-summary (if (fboundp 'jcode-emacs-tools-background-summary)
                         (jcode-emacs-tools-background-summary session)))
         (lines
          (append
           ;; Runtime rows (mirrors TUI Runtime section)
           (list
            (concat "◆ " (cond
                           ((and provider model) (format "%s/%s" provider model))
                           (model model)
                           (t "-"))
                    (if effort (format " (%s)" effort) "")))
           (list (concat "  Auth: " (or auth "-")
                    (if (and (stringp acct) (not (string-empty-p acct)))
                        (format " (%s)" acct) "")))
           (list (concat "  Ctx: "
                    (if (numberp used) (jcode-emacs-panels--format-tokens used) "-")
                    (if (and (numberp cap) (> cap 0))
                        (format " / %s%s"
                                (jcode-emacs-panels--format-tokens cap)
                                (if ctx-pct (format " (%d%%)" ctx-pct) ""))
                      "")))
           (list (concat "  Dir: " (or (and (stringp dir)
                                        (file-name-nondirectory
                                         (directory-file-name dir)))
                                   "-")
                    (if branch (format "   %s" branch) "")))
           ;; Background tasks (TUI ⏳ compact section)
           (when (and (stringp bg-summary) (not (string-empty-p bg-summary)))
             (list (concat "⏳ " bg-summary)))
           ;; Last turn token usage (TUI in/out status-line facts)
           (let* ((turn-usage (jcode-emacs--session-last-turn-usage session))
                  (tin (and (hash-table-p turn-usage)
                            (jcode-emacs-info--get turn-usage "input")))
                  (tout (and (hash-table-p turn-usage)
                            (jcode-emacs-info--get turn-usage "output"))))
             (when (and (numberp tin) (numberp tout))
               (list (format "⇅ last turn: in %s / out %s"
                             (jcode-emacs-panels--format-tokens tin)
                             (jcode-emacs-panels--format-tokens tout)))))
           ;; Side panel page titles (TUI side-panel summary row)
           (let* ((side (jcode-emacs--session-side-panel session))
                  (pages (append (jcode-emacs-info--get side "pages") nil)))
             (when pages
               (list (format "▤ side panel: %s"
                             (mapconcat (lambda (page)
                                          (or (jcode-emacs-info--get page "title")
                                              "?"))
                                        pages ", ")))))
           ;; Todos section (TUI-style compact counts + pending items)
           (when todos
             (cons
              (format "Todos: %d done / %d total" done-count (length todos))
              (let* ((pending (cl-remove-if
                               (lambda (todo)
                                 (member (jcode-emacs-info--get todo "status")
                                         '("completed" "done" "cancelled")))
                               todos))
                     (max-show 5)
                     (shown (seq-take pending max-show)))
                (append
                 (mapcar (lambda (todo)
                           (format "  ○ %s"
                                   (jcode-emacs-info--value
                                    (jcode-emacs-info--get todo "content"))))
                         shown)
                 (when (> (length pending) max-show)
                   (list (format "  +%d more" (- (length pending)
                                                 max-show))))))))
           ;; Side panel + errors only when present
           (when (jcode-emacs--session-last-error session)
             (list (concat "Error: " (jcode-emacs--session-last-error session))))
           (unless caps
             (list "(no capabilities)")))))
    (concat (mapconcat #'identity lines "\n") "\n")))

(defun jcode-emacs-info--git-branch (dir)
  "Return the current git branch name in DIR, or nil."
  (when (and (stringp dir) (not (string-empty-p dir)) (file-directory-p dir))
    (let ((default-directory (file-name-as-directory dir)))
      (ignore-errors
        (string-trim
         (car (process-lines "git" "branch" "--show-current")))))))

(defun jcode-emacs-info--render-overview (session)
  "Render overview for SESSION into its buffer."
  (let ((buf (jcode-emacs-info--prepare-buffer
              jcode-emacs-info-overview-buffer-name 'overview session)))
    (jcode-emacs-info--write buf (jcode-emacs-info--format-overview session))))

(defun jcode-emacs-info-handle-runtime-info (session frame)
  "Store `runtime_info' FRAME on SESSION and refresh its overview buffer."
  (when (hash-table-p frame)
    (setf (jcode-emacs--session-runtime-info session) frame))
  (let ((buf (get-buffer jcode-emacs-info-overview-buffer-name)))
    (when (and (buffer-live-p buf)
               (eq (buffer-local-value 'jcode-emacs-info--session buf) session))
      (jcode-emacs-info--write buf (jcode-emacs-info--format-overview session))))
  session)

(defun jcode-emacs-overview (&optional session display)
  "Show a read-only overview window for SESSION (default: current session).
DISPLAY follows `jcode-emacs-info--display-result': nil selects the
window, `no-select' does not move focus, `none' only updates the buffer."
  (interactive)
  (let* ((session (jcode-emacs-info--resolve-session session))
         (conn (jcode-emacs--session-connection session))
         (buf (jcode-emacs-info--render-overview session)))
    (when (and (jcode-emacs-session--connection-live-p conn)
               (jcode-emacs-protocol-capability-p conn "runtime_info"))
      (ignore-errors
        (let ((retry-count 0))
          (cl-labels ((request-info ()
                       (jcode-emacs-protocol-request
                        conn "get_runtime_info"
                        (list (cons "session_id" (jcode-emacs--session-id session)))
                        (lambda (frame)
                          (cond
                           ((and (hash-table-p frame)
                                 (equal (gethash "ev" frame) "runtime_info"))
                            (jcode-emacs-info-handle-runtime-info session frame))
                           ((and (hash-table-p frame)
                                 (equal (gethash "ev" frame) "error"))
                            (let ((msg (or (gethash "message" frame) "unknown error")))
                              ;; Startup race: the server parks get_runtime_info
                              ;; until the model catalog arrives; one delayed
                              ;; retry rides out slow daemon starts.
                              (if (and (string-match-p "timed out" msg)
                                       (< retry-count 1))
                                  (progn
                                    (setq retry-count (1+ retry-count))
                                    (run-at-time 3 nil #'request-info))
                                (message "jcode-emacs: get_runtime_info error: %s"
                                         msg)))))))))
            (request-info)))))
    (jcode-emacs-info--display-result buf display)))

;;; Memory

(defun jcode-emacs-info--format-memory (session result)
  "Render memory runtime-command RESULT for SESSION.
TUI-aligned: a compact status line plus readable message/data."
  (let* ((data (jcode-emacs-info--get result "data"))
         (message (jcode-emacs-info--get result "message"))
         (activity (jcode-emacs-info--get data "activity"))
         (agent (jcode-emacs-info--get activity "agent"))
         (session-activity (jcode-emacs-info--get activity "session"))
         (injections (jcode-emacs-info--get session-activity "memory_injections"))
         (messages (jcode-emacs-info--get session-activity "messages"))
         (pipeline (jcode-emacs-info--get data "pipeline_active"))
         (enabled (jcode-emacs-info--get data "enabled"))
         (status (cond
                  ((jcode-emacs-info--truthy pipeline) "working")
                  ((jcode-emacs-info--truthy enabled) "idle")
                  (t "disabled")))
         (lines
          (list
           (format "🧠 memory · %s" status)
           (format "Injections: %s   Messages: %s"
                   (jcode-emacs-info--value (jcode-emacs-info--get injections "count"))
                   (jcode-emacs-info--value (jcode-emacs-info--get messages "count")))
           ""
           (let ((m (if (stringp message) message "")))
             (if (string-empty-p m) "(empty)" m))
           ""
           "── data ──"
           (jcode-emacs-info--json data))))
    (concat (mapconcat #'identity lines "\n") "\n")))

(defun jcode-emacs-info--truthy (value)
  "Return non-nil for JSON truthy VALUE."
  (and (not (memq value '(nil :false :json-false false)))
       (not (equal value "false"))))

(defun jcode-emacs-info--render-memory-error (session notice)
  "Render a readable memory error NOTICE for SESSION."
  (let ((buf (jcode-emacs-info--prepare-buffer
              jcode-emacs-info-memory-buffer-name 'memory session)))
    (jcode-emacs-info--write
     buf
     (concat "# Memory\n"
             (format "Session: %s\n" (or (jcode-emacs--session-id session) ""))
             "\n"
             notice "\n"))))

(defun jcode-emacs-info-handle-runtime-command-result (session frame)
  "Store a memory runtime result FRAME for SESSION and refresh its buffer."
  (when (and (hash-table-p frame)
             (equal (jcode-emacs-info--get frame "command") "memory"))
    (setf (jcode-emacs--session-memory-result session) frame)
    (let ((buf (get-buffer jcode-emacs-info-memory-buffer-name)))
      (when (and (buffer-live-p buf)
                 (eq (buffer-local-value 'jcode-emacs-info--session buf) session))
        (jcode-emacs-info--write buf (jcode-emacs-info--format-memory session frame)))))
  session)

(defun jcode-emacs-memory (&optional session display)
  "Open the read-only memory info window for SESSION.
Sends `runtime_command' with command \"memory\" and renders its
`message' and `data'; capability/connection/errors show readable text.
DISPLAY is handled as in `jcode-emacs-overview'."
  (interactive)
  (let* ((session (jcode-emacs-info--resolve-session session))
         (conn (jcode-emacs--session-connection session))
         (buf (jcode-emacs-info--prepare-buffer
               jcode-emacs-info-memory-buffer-name 'memory session)))
    (cond
     ((not (jcode-emacs-session--connection-live-p conn))
      (jcode-emacs-info--write
       buf
       (concat "# Memory\n"
               (format "Session: %s\n\n" (or (jcode-emacs--session-id session) ""))
               "Not connected; open a session connection first.\n")))
     ((not (jcode-emacs-protocol-capability-p conn "runtime_commands"))
      (jcode-emacs-info--write
       buf
       (concat "# Memory\n"
               (format "Session: %s\n\n" (or (jcode-emacs--session-id session) ""))
               "This bridge does not advertise the `runtime_commands' capability; memory is unavailable.\n")))
     (t
      (jcode-emacs-info--write
       buf
       (concat "# Memory\n"
               (format "Session: %s\n\n" (or (jcode-emacs--session-id session) ""))
               "Querying memory...\n"))
      (ignore-errors
        (jcode-emacs-protocol-request
         conn "runtime_command"
         (list (cons "session_id" (jcode-emacs--session-id session))
               (cons "command" "memory")
               (cons "args" []))
         (lambda (frame)
           (cond
            ((and (hash-table-p frame)
                  (equal (gethash "ev" frame) "error"))
             (jcode-emacs-info--render-memory-error
              session
              (format "Memory query failed: %s"
                      (or (gethash "message" frame) "unknown error"))))
            ((and (hash-table-p frame)
                  (equal (gethash "ev" frame) "runtime_command_result"))
             (jcode-emacs-info-handle-runtime-command-result session frame))
            (t
             (jcode-emacs-info--render-memory-error
              session "Memory query returned an unexpected reply."))))
         15))))
    (jcode-emacs-info--display-result buf display)))

;;; Commits

(defun jcode-emacs-info--git-log (dir)
  "Run git log in DIR, returning (STATUS . DATA).
STATUS is `ok', `empty' or `error'; DATA is a list of parsed entries
or an error string."
  (cond
   ((not (and (stringp dir) (not (string-empty-p dir))
              (file-directory-p dir)))
    (list 'error (format "Working directory not found: %s" (or dir "-"))))
   ((not (executable-find "git"))
    (list 'error "git executable not found"))
   (t
    (condition-case err
        (with-temp-buffer
          (let* ((default-directory (file-name-as-directory dir))
                 (status (call-process
                          "git" nil t nil "log" "-n" "20" "--date=short"
                          "--pretty=format:%h%x1f%ad%x1f%an%x1f%D%x1f%s")))
            (cond
             ((and (integerp status) (zerop status))
              (let ((lines (split-string (buffer-string) "\n" t)))
                (if (null lines)
                    (list 'empty nil)
                  (let ((entries
                         (mapcar
                          (lambda (line)
                            (let* ((fields (split-string line "\x1f" nil))
                                   (hash (or (nth 0 fields) ""))
                                   (date (or (nth 1 fields) ""))
                                   (author (or (nth 2 fields) ""))
                                   (refs (or (nth 3 fields) ""))
                                   (subject (mapconcat #'identity (nthcdr 4 fields) "\x1f")))
                              (list hash date author refs subject)))
                          lines)))
                    (list 'ok entries)))))
             (t
              (let ((err (string-trim (buffer-string))))
                (cond
                 ((string-match-p "does not have any commits yet" err)
                  (list 'empty nil))
                 (t
                  (list 'error
                        (if (string-empty-p err)
                            "Not a git repository or git log failed"
                          err)))))))))
      (file-missing
       (list 'error "git executable not found"))
      (error
       (list 'error (error-message-string err)))))))

(defun jcode-emacs-info--copy-hash (button)
  "Copy BUTTON's commit hash to the kill ring."
  (let ((hash (button-get button 'hash)))
    (when (stringp hash)
      (kill-new hash)
      (message "Copied commit %s" hash))))

(defun jcode-emacs-info--render-commits (session)
  "Render local git commits for SESSION's working dir."
  (let* ((buf (jcode-emacs-info--prepare-buffer
               jcode-emacs-info-commits-buffer-name 'commits session))
         (dir (jcode-emacs--session-working-dir session))
         (result (jcode-emacs-info--git-log dir))
         (status (car result))
         (data (cadr result)))
    (with-current-buffer buf
      (let ((inhibit-read-only t))
        (erase-buffer)
        (insert "# Commits\n")
        (insert (format "Directory: %s\n\n"
                        (propertize (or dir "-") 'face 'jcode-emacs-link-face)))
        (pcase status
          ('ok
           (dolist (entry data)
             (let ((hash (nth 0 entry))
                   (date (nth 1 entry))
                   (author (nth 2 entry))
                   (refs (nth 3 entry))
                   (subject (nth 4 entry)))
               (insert (propertize "● " 'face 'jcode-emacs-commit-face))
               (if (fboundp 'insert-text-button)
                   (insert-text-button
                    hash
                    'action #'jcode-emacs-info--copy-hash
                    'follow-link t
                    'hash hash)
                 (insert hash))
               (insert (format "  %s  %s%s  %s\n"
                               date author
                               (if (string-empty-p refs)
                                   ""
                                 (format " [%s]" refs))
                               subject)))))
          ('empty
           (insert "(no commits)\n"))
          ('error
           (insert (format "Unable to read commits: %s\n" data))))
        (goto-char (point-min))))
    buf))

;;; Refresh

(defun jcode-emacs-info-reposition-on-layout-change ()
  "Re-anchor the visible info posframe after a window-layout change.
Runs from `window-configuration-change-hook': splits, deletes and
resizes reposition the posframe so it keeps hugging the anchor
window's right edge.  Cheap no-op when no posframe is showing.
Skips events raised by the posframe's own child frame: re-showing
from inside the child frame makes posframe take the child frame as
its parent-frame (circular specification) and the fallback window
split then runs inside the one-window child frame."
  (when (and (jcode-emacs-info--posframe-available-p)
             ;; Not running inside a posframe child frame: re-showing
             ;; from there makes posframe take the child frame as its
             ;; parent-frame (circular specification) and the fallback
             ;; window split runs in the one-window child frame.
             (null (frame-parameter nil 'posframe-buffer))
             ;; Only react to the anchor window's own frame.
             (window-live-p (jcode-emacs-info--transcript-window)))
    (dolist (buf (seq-filter #'buffer-live-p
                             jcode-emacs-info--posframe-buffers))
      (ignore-errors
        (jcode-emacs-info--posframe-display buf)))))

(add-hook 'window-configuration-change-hook
          #'jcode-emacs-info-reposition-on-layout-change)

(defun jcode-emacs-info-refresh ()
  "Refresh the current info buffer (`g').
If the buffer has no visible window, only its contents are updated;
refreshing never reopens a window the user closed."
  (interactive)
  (let ((kind jcode-emacs-info--kind)
        (session jcode-emacs-info--session)
        (display (if (get-buffer-window (current-buffer))
                     'no-select
                   'none)))
    (pcase kind
      ('overview (jcode-emacs-overview session display))
      ('memory (jcode-emacs-memory session display))
      ('commits (jcode-emacs-commits session display))
      (_ (user-error "jcode-emacs: current buffer is not a jcode info buffer")))))

(defun jcode-emacs-commits (&optional session display)
  "Show recent git commits for SESSION's working directory.
DISPLAY is handled as in `jcode-emacs-overview'."
  (interactive)
  (let* ((session (jcode-emacs-info--resolve-session session))
         (buf (jcode-emacs-info--render-commits session)))
    (jcode-emacs-info--display-result buf display)))

(defun jcode-emacs-info-auto-open (session)
  "Open configured automatic info windows for SESSION without selecting.
Runs only once per session open/switch in interactive use, respects
`jcode-emacs-auto-info-windows', and degrades to a message on errors.
Returns the list of info buffers opened."
  (let (opened)
    (when (and session
               (not noninteractive)
               (not (eq jcode-emacs-info--auto-opened-session session)))
      (setq jcode-emacs-info--auto-opened-session session)
      (dolist (kind (jcode-emacs-info--auto-kinds))
        (condition-case err
            (let ((buf (pcase kind
                         ('overview (jcode-emacs-overview session 'no-select))
                         ('memory (jcode-emacs-memory session 'no-select))
                         ('commits (jcode-emacs-commits session 'no-select))
                         (_ nil))))
              (when buf
                (push buf opened)))
          (error
           (message "jcode-emacs: cannot open %s info window: %s"
                    kind (error-message-string err))))))
    (nreverse opened)))

(defun jcode-emacs-info-restore-windows (session)
  "Redisplay existing automatic info buffers for SESSION without selecting.
Only buffers for SESSION that are still live and listed in
`jcode-emacs-auto-info-windows' are shown; new buffers are not created."
  (when (and session (not noninteractive))
    (dolist (kind (jcode-emacs-info--auto-kinds))
      (let* ((name (jcode-emacs-info--buffer-name-for-kind kind))
             (buf (and name (get-buffer name))))
        (when (and (buffer-live-p buf)
                   (eq (buffer-local-value 'jcode-emacs-info--session buf)
                       session))
          (jcode-emacs-info--display buf t))))))

(provide 'jcode-emacs-info-windows)

;;; jcode-emacs-info-windows.el ends here
